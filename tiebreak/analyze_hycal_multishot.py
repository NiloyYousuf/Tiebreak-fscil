#!/usr/bin/env python3
"""Analyze the nine HyCal multi-shot cells required by VENUE Table 1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_exact_multiscore import METRICS, aggregate_behavior, paired


DATASETS = ("cifar100", "cub200", "miniimagenet")
SHOTS = (1, 10, 20)
MEAN_KEYS = {
    "avg": "mean_avg",
    "final": "mean_final",
    "base_final": "mean_base_final",
    "novel_final": "mean_novel_final",
    "harm_avg": "mean_harm_avg",
    "pd": "mean_pd",
}


def validate_arm(arm: dict, context: str) -> None:
    rows = arm.get("per_seed", [])
    if [row.get("seed") for row in rows] != list(range(1, 21)):
        raise RuntimeError(f"{context}: incomplete or unordered seed rows")
    for metric, mean_key in MEAN_KEYS.items():
        expected = sum(float(row[metric]) for row in rows) / len(rows)
        if abs(expected - float(arm[mean_key])) > 1e-10:
            raise RuntimeError(f"{context}: {mean_key} does not recompute")


def load_cell(run: Path, dataset: str, shots: int) -> dict:
    path = run / "results" / f"k{shots}" / f"{dataset}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "tiebreak_compact-multiscore-exact-eval-v1":
        raise RuntimeError(f"{path}: unexpected schema")
    if payload.get("dataset") != dataset:
        raise RuntimeError(f"{path}: dataset mismatch")
    if int(payload.get("shots", -1)) != shots or int(
        payload.get("operating_shots", -1)
    ) != shots:
        raise RuntimeError(f"{path}: target/operating shot mismatch")
    if payload.get("completed_seeds") != list(range(1, 21)):
        raise RuntimeError(f"{path}: incomplete seeds")
    if payload.get("trained_comparators_run") is not False:
        raise RuntimeError(f"{path}: trained comparator flag changed")
    if set(payload.get("arms", {})) != {"anchor_hycal", "tiebreak_hycal"}:
        raise RuntimeError(f"{path}: expected only the matched HyCal pair")
    integrity = payload.get("integrity", {})
    if integrity.get("all_pass") is not True:
        raise RuntimeError(f"{path}: evaluator integrity failure")
    if len(integrity.get("support_manifests", [])) != 20:
        raise RuntimeError(f"{path}: expected 20 verified support manifests")

    anchor = payload["arms"]["anchor_hycal"]
    method = payload["arms"]["tiebreak_hycal"]
    validate_arm(anchor, f"{dataset}/k{shots}/HyCal")
    validate_arm(method, f"{dataset}/k{shots}/HyCal+TIEBREAK")
    if [row["seed"] for row in anchor["per_seed"]] != [
        row["seed"] for row in method["per_seed"]
    ]:
        raise RuntimeError(f"{path}: paired seed identity changed")

    config = anchor["config"]
    expected_config = {
        "lambda": 1e-4,
        "gamma": 1.0,
        "alpha": 1.0,
        "beta": 0.0,
    }
    for key, value in expected_config.items():
        if float(config.get(key, float("nan"))) != value:
            raise RuntimeError(f"{path}: HyCal {key} changed")
    if config.get("beta_zero_convention") != "right-sided logistic limit":
        raise RuntimeError(f"{path}: beta-zero convention changed")

    contrasts = {
        metric: paired(method["per_seed"], anchor["per_seed"], metric)
        for metric in METRICS
    }
    return {
        "public_config": {
            "K": int(method["config"]["K"]),
            "eta": float(method["config"]["eta"]),
        },
        "anchor": {key: anchor[key] for key in MEAN_KEYS.values()},
        "tiebreak": {key: method[key] for key in MEAN_KEYS.values()},
        "paired_tiebreak_minus_anchor": contrasts,
        "behavior": aggregate_behavior(method["per_seed"]),
        "runtime_seconds": float(payload["runtime_seconds"]),
        "result_artifact": str(path.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--markdown", required=True, type=Path)
    args = parser.parse_args()

    report = {
        "schema": "tiebreak_hycal-multishot-analysis-v1",
        "datasets": {},
        "shots": list(SHOTS),
        "paired_unit": "support seed",
        "scorer": "frozen equation-level HyCal reconstruction",
        "one_shot_interpretation": (
            "alpha=1,beta=0 right-sided limit gives weight 0.5 for each "
            "one-shot novel class"
        ),
        "target_result_may_not_select_reconstruction_or_tiebreak_operating_point": True,
        "all_pass": True,
    }
    lines = [
        "# HyCal multi-shot completion for VENUE Table 1",
        "",
        "Every row is a 20-seed matched HyCal / HyCal + TIEBREAK comparison; TIEBREAK is re-derived from shot-matched labeled-base pseudo-episodes.",
        "",
        "| Dataset | Shots | K | eta | HyCal Avg | +TIEBREAK Avg | Delta Avg (95% CI) | W/T/L | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        dataset_rows = {}
        for shots in SHOTS:
            cell = load_cell(args.run_dir, dataset, shots)
            dataset_rows[str(shots)] = cell
            effect = cell["paired_tiebreak_minus_anchor"]["avg"]
            lines.append(
                "| %s | %d | %d | %.6f | %.3f | %.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %.1f |"
                % (
                    dataset,
                    shots,
                    cell["public_config"]["K"],
                    cell["public_config"]["eta"],
                    cell["anchor"]["mean_avg"],
                    cell["tiebreak"]["mean_avg"],
                    effect["mean"],
                    effect["ci95"][0],
                    effect["ci95"][1],
                    effect["wins"],
                    effect["ties"],
                    effect["losses"],
                    cell["runtime_seconds"],
                )
            )
        report["datasets"][dataset] = dataset_rows

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
