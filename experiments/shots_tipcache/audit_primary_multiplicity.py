#!/usr/bin/env python3
"""Audit family-wise sign evidence for the 24 primary five-shot pairs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
DIRECT = (
    "clip_zeroshot",
    "cosine_ncm",
    "teen",
    "shared_lda",
    "bimc_sgl",
    "bimc_ens",
)


def exact_two_sided_sign_p(values: list[float]) -> float:
    nonzero = [value for value in values if value != 0.0]
    wins = sum(value > 0.0 for value in nonzero)
    tail = min(wins, len(nonzero) - wins)
    return min(
        1.0,
        2.0
        * sum(math.comb(len(nonzero), index) for index in range(tail + 1))
        / (2 ** len(nonzero)),
    )


def holm(rows: list[dict], alpha: float = 0.05) -> None:
    ordered = sorted(rows, key=lambda row: row["sign_p"])
    running = 0.0
    active = True
    for rank, row in enumerate(ordered):
        factor = len(ordered) - rank
        running = max(running, min(1.0, row["sign_p"] * factor))
        row["holm_adjusted_p"] = running
        row["holm_reject_zero_median"] = bool(
            active and row["sign_p"] <= alpha / factor
        )
        if not row["holm_reject_zero_median"]:
            active = False


def values(payload: dict, left: str, right: str) -> list[float]:
    left_rows = payload["arms"][left]["per_seed"]
    right_rows = payload["arms"][right]["per_seed"]
    if [row["seed"] for row in left_rows] != list(range(1, 21)) or [
        row["seed"] for row in right_rows
    ] != list(range(1, 21)):
        raise RuntimeError("primary support-seed identity mismatch")
    return [float(a["avg"]) - float(b["avg"]) for a, b in zip(left_rows, right_rows)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root")
    parser.add_argument("--direct-dir")
    parser.add_argument("--fdr-dir")
    parser.add_argument("--hycal-dir")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.results_root:
        root = Path(args.results_root)
        paths = {
            "direct": root / "TIEBREAK_MULTISCORE" / "results",
            "fdr": root / "TIEBREAK_FDR-MULTISHOT-20260812" / "results" / "k5",
            "hycal": root / "TIEBREAK_HYCAL" / "results",
        }
    elif args.direct_dir and args.fdr_dir and args.hycal_dir:
        paths = {
            "direct": Path(args.direct_dir),
            "fdr": Path(args.fdr_dir),
            "hycal": Path(args.hycal_dir),
        }
    else:
        parser.error(
            "provide --results-root or all of --direct-dir, --fdr-dir, --hycal-dir"
        )
    rows = []
    for dataset in DATASETS:
        direct = json.loads((paths["direct"] / f"{dataset}.json").read_text())
        for scorer in DIRECT:
            differences = values(
                direct, f"tiebreak_{scorer}", f"anchor_{scorer}"
            )
            rows.append(
                {
                    "dataset": dataset,
                    "scorer": scorer,
                    "mean_delta_avg": sum(differences) / len(differences),
                    "wins": sum(value > 0.0 for value in differences),
                    "ties": sum(value == 0.0 for value in differences),
                    "losses": sum(value < 0.0 for value in differences),
                    "sign_p": exact_two_sided_sign_p(differences),
                }
            )
        for scorer, directory in (("fdr", "fdr"), ("hycal", "hycal")):
            payload = json.loads((paths[directory] / f"{dataset}.json").read_text())
            differences = values(
                payload, f"tiebreak_{scorer}", f"anchor_{scorer}"
            )
            rows.append(
                {
                    "dataset": dataset,
                    "scorer": scorer,
                    "mean_delta_avg": sum(differences) / len(differences),
                    "wins": sum(value > 0.0 for value in differences),
                    "ties": sum(value == 0.0 for value in differences),
                    "losses": sum(value < 0.0 for value in differences),
                    "sign_p": exact_two_sided_sign_p(differences),
                }
            )
    holm(rows)
    output = {
        "schema": "tiebreak_primary-multiplicity-audit-v1",
        "family": "24 primary five-shot scorer--dataset Avg comparisons",
        "paired_unit": "support resampling under a fixed class order and fixed query set",
        "test": "exact two-sided paired sign test",
        "familywise_method": "Holm step-down at alpha=0.05",
        "all_mean_effects_positive": all(row["mean_delta_avg"] > 0.0 for row in rows),
        "all_holm_reject_zero_median": all(
            row["holm_reject_zero_median"] for row in rows
        ),
        "maximum_holm_adjusted_p": max(row["holm_adjusted_p"] for row in rows),
        "comparisons": rows,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=1) + "\n")
    temporary.replace(path)
    print(
        "comparisons=%d all_holm=%s max_adjusted=%.9g"
        % (len(rows), output["all_holm_reject_zero_median"], output["maximum_holm_adjusted_p"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
