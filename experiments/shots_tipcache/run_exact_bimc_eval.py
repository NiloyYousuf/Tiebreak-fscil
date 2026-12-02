"""E032: unchanged legacy BiMC-Ens with a base-only-derived TIEBREAK layer.

The anchor scores are produced by the exact scorer used to create
``unified_legacy_transfer_20260719``.  TIEBREAK sees those scores but cannot alter
any BiMC-Ens parameter or internal expert.  Its shortlist, gate coverage,
predictive shrinkage, and two non-negative strengths come exclusively from the
separate labelled-base pseudo-FSCIL derivation artifact supplied with
``--operating``.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from core import (DEV, ROOT, SPECS, Bundle, class_agreement, tiebreak_defaults,
                  tiebreak_parts, frozen, harmonic, margin_threshold, pair_stats,
                  prompt_axis)


ANCHOR = "anchor_bimc_exact"
TIEBREAK = "exact_bimc_tiebreak"
OPEN = "exact_bimc_tiebreak_open"


def parse_seeds(text: str) -> list[int]:
    values: list[int] = []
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


def precise_metric(pred: torch.Tensor, labels: torch.Tensor, num_base: int):
    correct = pred == labels
    base_mask = labels < int(num_base)
    novel_mask = ~base_mask
    overall = 100.0 * float(correct.float().mean())
    base = 100.0 * float(correct[base_mask].float().mean())
    novel = (
        100.0 * float(correct[novel_mask].float().mean())
        if int(novel_mask.sum()) else None
    )
    harm = None if novel is None else harmonic(base, novel)
    return {"acc": overall, "base": base, "novel": novel, "harm": harm}


def summarize_precise(seed: int, rows: list[dict], legacy_rows: list[dict]):
    acc = [row["acc"] for row in rows]
    base = [row["base"] for row in rows]
    novel = [row["novel"] for row in rows if row["novel"] is not None]
    harms = [row["harm"] for row in rows if row["harm"] is not None]
    return {
        "seed": int(seed),
        "sessions": acc,
        "session_metrics": rows,
        "avg": sum(acc) / len(acc),
        "base_avg": sum(base) / len(base),
        "novel_avg": None if not novel else sum(novel) / len(novel),
        "harm_avg": None if not harms else sum(harms) / len(harms),
        "final": acc[-1],
        "base_final": rows[-1]["base"],
        "novel_final": rows[-1]["novel"],
        "pd": acc[0] - acc[-1],
        # This is deliberately computed by the frozen legacy aggregation path.
        # It is the identity fingerprint checked against all old seed files.
        "legacy_curve": legacy_rows,
        "legacy_summary": frozen.core.summarize_curve(legacy_rows),
    }


def mean_field(rows: list[dict], key: str):
    vals = [float(row[key]) for row in rows if row.get(key) is not None]
    return None if not vals else sum(vals) / len(vals)


def arm_payload(config: dict, rows: list[dict]):
    return {
        "config": config,
        "per_seed": rows,
        "mean_avg": mean_field(rows, "avg"),
        "mean_final": mean_field(rows, "final"),
        "mean_base_final": mean_field(rows, "base_final"),
        "mean_novel_final": mean_field(rows, "novel_final"),
        "mean_harm_avg": mean_field(rows, "harm_avg"),
        "mean_pd": mean_field(rows, "pd"),
    }


def cfg_float(node, key: str, fallback):
    try:
        return float(node[key])
    except Exception:
        return float(fallback)


def load_operating(path: str | None, dataset: str):
    if path is None:
        return None, None
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != "ojcs-e032-exact-bimc-tiebreak-derivation-v1":
        raise RuntimeError("unexpected TIEBREAK derivation schema")
    if payload.get("dataset") != dataset:
        raise RuntimeError("TIEBREAK derivation dataset mismatch")
    record = payload["portability"][ANCHOR]
    best = record["best"]
    selected = best["acc_selector"]
    operating = {
        "K": int(best["K"]),
        "q": float(best["q"]),
        "nuD": float(best["nuD"]),
        "etaN": float(selected["etaN"]),
        "etaB": float(selected["etaB"]),
        "derivation_accuracy": float(selected["acc"]),
        "derivation_improvement": float(selected["acc_improvement"]),
        "derivation_coverage": float(selected["coverage"]),
    }
    if operating["etaN"] < 0 or operating["etaB"] < 0:
        raise RuntimeError("TIEBREAK derivation produced a negative strength")
    return operating, payload


def checkpoint(path: Path, dataset: str, seeds: list[int], anchor_cfg: dict,
               tiebreak_cfg: dict | None, rows: dict, runtime: float,
               derivation_path: str | None):
    arms = {ANCHOR: arm_payload(anchor_cfg, rows[ANCHOR])}
    if tiebreak_cfg is not None:
        arms[TIEBREAK] = arm_payload(dict(tiebreak_cfg, gate="derived"), rows[TIEBREAK])
        arms[OPEN] = arm_payload(dict(tiebreak_cfg, gate="open"), rows[OPEN])
    payload = {
        "schema": "ojcs-e032-exact-bimc-tiebreak-eval-v1",
        "dataset": dataset,
        "seeds": seeds,
        "completed_seeds": [row["seed"] for row in rows[ANCHOR]],
        "protocol": (
            "exact frozen legacy BiMC-Ens score path; TIEBREAK quantities derived "
            "on labelled-base pseudo-FSCIL episodes only; matched target rows"
        ),
        "anchor_score_function": (
            "run_testfree_threebranch_cifar100_promptcmp.build_ensemble_scores"
        ),
        "derivation_artifact": derivation_path,
        "arms": arms,
        "runtime_seconds": runtime,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    tmp.replace(path)


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument("--operating")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if not args.baseline_only and not args.operating:
        parser.error("--operating is required unless --baseline-only is set")

    started = time.time()
    dataset = args.dataset
    spec = SPECS[dataset]
    operating, _ = load_operating(args.operating, dataset)

    # Mirror the legacy runner's setup order.  The DatasetManager supplies the
    # canonical training labels and class schedule used by the frozen scorer.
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
        "alpha": cfg_float(
            cfg.DATASET, "ENSEMBLE_ALPHA", cache.get("ensemble_alpha", 0.6)
        ),
        "beta": float(cache["beta"]),
        "lambda_i": float(cache["lambda_i"]),
        "lambda_t": float(cache["lambda_t"]),
        "tau": float(cache["tau"]),
        "gamma_base": cfg_float(
            cfg.TRAINER.BiMC, "GAMMA_BASE", cache.get("gamma_base", 1.0)
        ),
        "gamma_inc": cfg_float(
            cfg.TRAINER.BiMC, "GAMMA_INC", cache.get("gamma_inc", 1.0)
        ),
    }
    tiebreak_cfg = None
    if operating is not None:
        tiebreak_cfg = {
            **operating,
            "statistic": "bounded predictive log-likelihood ratio",
            "axis": "antisymmetric pair-prompt direction",
            "agreement_weight": True,
            "support_reliability": True,
            "roles": "separate novel-touching/base-base",
            "information_boundary": "labelled base rows only",
        }

    rows = {ANCHOR: [], TIEBREAK: [], OPEN: []}
    output = Path(args.out)
    for seed in seeds:
        cfg.defrost()
        cfg.SEED = int(seed)
        cfg.freeze()
        frozen.ref.set_seed(int(seed))
        random.seed(int(seed))
        dm = frozen.ref.DatasetManager(cfg)
        support_state = frozen.ref.build_seed_support_state(dm, bundle.train_f)

        # The gate threshold is an operating quantity derived from labelled
        # session-0 rows under the exact same immutable anchor.
        _, _, base_scores = frozen.ref.build_ensemble_scores(
            cache,
            dm,
            bundle.train_f,
            train_targets,
            feats_by_class,
            support_state,
            0,
            cfg,
        )
        mhat = None if operating is None else margin_threshold(base_scores, operating["q"])

        metric_rows = {ANCHOR: [], TIEBREAK: [], OPEN: []}
        legacy_rows = {ANCHOR: [], TIEBREAK: [], OPEN: []}
        behavior = {
            TIEBREAK: {"queries": 0, "gate_on": 0, "changed": 0, "rescued": 0, "harmed": 0},
            OPEN: {"queries": 0, "gate_on": 0, "changed": 0, "rescued": 0, "harmed": 0},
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
            legacy_rows[ANCHOR].append(
                frozen.core.metric_row(anchor_pred, labels, num_base, task)
            )

            if operating is not None:
                lab_by_class = {
                    int(c): feats_by_class[int(c)] for c in range(num_base)
                }
                for session in range(1, task + 1):
                    for class_id in support_state["task_novel_classes"][session]:
                        lab_by_class[int(class_id)] = support_state[
                            "support_by_class"
                        ][int(class_id)]
                lab = [lab_by_class[int(class_id)] for class_id in ids.tolist()]
                if len(lab) != ids.numel():
                    raise RuntimeError("seen-class/support-statistic order mismatch")

                H = pair[ids][:, ids]
                axis = prompt_axis(H, "antisym")
                edge, reliability = class_agreement(H, lab)
                mu, variance = pair_stats(
                    ids, axis, lab, operating["nuD"], bundle.d
                )
                stats = {
                    "mu": mu,
                    "s2": variance,
                    "e": edge,
                    "rho": reliability,
                }
                is_base = ids < num_base
                common = tiebreak_defaults(
                    dataset,
                    K=operating["K"],
                    q=operating["q"],
                    nuD=operating["nuD"],
                )
                for name, gate_mode in ((TIEBREAK, "derived"), (OPEN, "open")):
                    config = dict(common, gate=gate_mode)
                    parts = tiebreak_parts(
                        anchor_scores,
                        query,
                        ids,
                        H,
                        axis,
                        stats,
                        config,
                        float(mhat),
                        is_base,
                    )
                    corrected = parts.score(operating["etaN"], operating["etaB"])
                    prediction = ids[
                        parts.cols.gather(1, corrected.argmax(1, keepdim=True))
                    ].squeeze(1)
                    metric_rows[name].append(precise_metric(prediction, labels, num_base))
                    legacy_rows[name].append(
                        frozen.core.metric_row(prediction, labels, num_base, task)
                    )
                    changed = prediction != anchor_pred
                    anchor_ok = anchor_pred == labels
                    method_ok = prediction == labels
                    b = behavior[name]
                    b["queries"] += int(labels.numel())
                    b["gate_on"] += int(parts.gate.sum())
                    b["changed"] += int(changed.sum())
                    b["rescued"] += int((changed & ~anchor_ok & method_ok).sum())
                    b["harmed"] += int((changed & anchor_ok & ~method_ok).sum())

        rows[ANCHOR].append(
            dict(
                summarize_precise(seed, metric_rows[ANCHOR], legacy_rows[ANCHOR]),
                gate_threshold=mhat,
            )
        )
        if operating is not None:
            for name in (TIEBREAK, OPEN):
                b = behavior[name]
                b["gate_rate"] = b["gate_on"] / max(b["queries"], 1)
                rows[name].append(
                    dict(
                        summarize_precise(seed, metric_rows[name], legacy_rows[name]),
                        behavior=b,
                    )
                )

        elapsed = time.time() - started
        checkpoint(
            output,
            dataset,
            seeds,
            anchor_cfg,
            tiebreak_cfg,
            rows,
            elapsed,
            args.operating,
        )
        message = "dataset=%s seed=%d exact_bimc=%.6f" % (
            dataset,
            seed,
            rows[ANCHOR][-1]["avg"],
        )
        if operating is not None:
            message += " tiebreak=%.6f open=%.6f" % (
                rows[TIEBREAK][-1]["avg"], rows[OPEN][-1]["avg"]
            )
        print(message + " elapsed=%.1fs" % elapsed, flush=True)

    print("wrote %s" % output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
