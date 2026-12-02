#!/usr/bin/env python3
"""Derive scorer/TIEBREAK decision-set temperatures from base pseudo-sessions."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from scipy.optimize import minimize_scalar

from derive_compact_exact import class_balanced_session_weights
from derive_multiscore_compact import collect_all_k
from multiscore_anchors import ANCHORS, DISPLAY_NAMES
from run_exact_multiscore import load_operating
from variant_bridge import CANONICAL, validate_variant


def fit_temperature(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor):
    logit_scale = float(logits.std(unbiased=False).item())
    if not math.isfinite(logit_scale) or logit_scale <= 1e-12:
        logit_scale = 1.0
    lower = max(logit_scale * 1e-4, 1e-12)
    upper = max(logit_scale * 1e4, lower * 1e8)

    def objective(log_temperature: float) -> float:
        temperature = math.exp(float(log_temperature))
        log_probability = torch.log_softmax(logits / temperature, dim=1)
        return float(
            -(weights * log_probability.gather(1, target.unsqueeze(1)).squeeze(1)).sum()
        )

    result = minimize_scalar(
        objective,
        bounds=(math.log(lower), math.log(upper)),
        method="bounded",
        options={"xatol": 1e-8, "maxiter": 300},
    )
    temperature = math.exp(float(result.x))
    return {
        "temperature": temperature,
        "nll": float(result.fun),
        "nll_at_temperature_one": objective(0.0),
        "success": bool(result.success),
        "message": str(result.message),
        "logit_scale": logit_scale,
        "bounds": [lower, upper],
        "relative_bounds": [1e-4, 1e4],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--operating-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--variant",
        default=CANONICAL,
        help="TIEBREAK structure the temperatures are derived for",
    )
    args = parser.parse_args()
    try:
        variant = validate_variant(args.variant)
    except ValueError as error:
        parser.error(str(error))
    started = time.time()
    # Temperatures are structure-specific: they must be fitted on the same
    # rule they will later calibrate, never on the canonical shortlist.
    operating, artifacts, _ = load_operating(
        Path(args.operating_dir), args.dataset, variant=variant
    )
    scorers = {}
    for name in ANCHORS:
        records, isolation = collect_all_k(
            args.dataset, name, episodes_count=6, shots=5, variant=variant
        )
        config = operating[name]
        record = records[int(config.K)]
        covered = (
            record["shortlist"] == record["target_columns"].unsqueeze(1)
        ).any(1)
        if not bool(covered.any()):
            raise RuntimeError("no covered base pseudo-session rows")
        target_position = (
            record["shortlist"][covered]
            == record["target_columns"][covered].unsqueeze(1)
        ).float().argmax(1).long()
        weights = class_balanced_session_weights(
            record["labels"][covered], record["groups"][covered]
        )
        anchor_logits = record["standardized"][covered]
        tiebreak_logits = anchor_logits + float(config.eta) * record["correction"][covered]
        anchor_fit = fit_temperature(anchor_logits, target_position, weights)
        tiebreak_fit = fit_temperature(tiebreak_logits, target_position, weights)
        if not anchor_fit["success"] or not tiebreak_fit["success"]:
            raise RuntimeError("temperature optimization failed")
        scorers[name] = {
            "display_name": DISPLAY_NAMES[name],
            "K": int(config.K),
            "eta": float(config.eta),
            "operating_artifact": artifacts[name],
            "temperatures": {
                "anchor": anchor_fit["temperature"],
                "tiebreak": tiebreak_fit["temperature"],
            },
            "anchor_fit": anchor_fit,
            "tiebreak_fit": tiebreak_fit,
            "rows": int(record["labels"].numel()),
            "covered_rows": int(covered.sum()),
            "shortlist_truth_coverage": float(covered.float().mean()),
            "isolation_audit": isolation,
        }
        del records
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    payload = {
        "schema": "tiebreak_base-only-temperature-v1",
        "dataset": args.dataset,
        "variant": variant,
        "information_boundary": "labelled base rows and base-only pseudo-FSCIL episodes only",
        "objective": "class-balanced conditional NLL over the exact TIEBREAK decision shortlist",
        "target_rows_or_accuracy_used": False,
        "scorers": scorers,
        "runtime_seconds": time.time() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(output)
    print("wrote %s" % output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
