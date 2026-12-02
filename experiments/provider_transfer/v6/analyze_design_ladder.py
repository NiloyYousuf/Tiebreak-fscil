"""Does every component of the promoted rule still earn its complexity?

Reports the ladder twice.  The cumulative column is each rung against the
unchanged scorer, which is what a component table prints.  The incremental
column is each rung against the rung directly below it, which is what actually
answers whether a component can be dropped: a rung whose incremental delta is
indistinguishable from zero is paying complexity for nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")

# Ordered simplest-first; each rung adds exactly one described component.
LADDER = (
    ("cosine", "axis only"),
    ("heteroscedastic", "+ bounded evidence"),
    ("pooled_raw", "+ pooled variance (unbounded)"),
    ("canonical", "+ pooled + bounded  [paper Full TIEBREAK]"),
    ("support_selected_semantic_predictive_t", "+ semantic axis + predictive t"),
    ("failure2_base_anchor_guard", "+ base-anchor guard"),
    ("failure2_semantic_soft", "+ soft semantic fusion"),
    ("failure2_base_guard_semantic_soft", "+ guard + soft  [promoted]"),
)
# Incremental parents.  The evidence-model arms are one-factor controls that
# each branch off the raw axis, not a chain: pooled_raw adds pooling to cosine,
# it does not add anything to heteroscedastic.  Chaining them would score
# pooled_raw against an arm that differs by two components at once.  canonical
# is the combination, so its honest parent is the better of the two one-factor
# arms; heteroscedastic is used because it is the stronger of the pair.
# The two new mechanisms both branch off the incumbent, as does their union.
PARENT = {
    "heteroscedastic": "cosine",
    "pooled_raw": "cosine",
    "canonical": "heteroscedastic",
    "failure2_base_anchor_guard": "support_selected_semantic_predictive_t",
    "failure2_semantic_soft": "support_selected_semantic_predictive_t",
    "failure2_base_guard_semantic_soft": "support_selected_semantic_predictive_t",
}
METRIC = "avg"


def paired(values: list[float]) -> dict:
    n = len(values)
    mean = statistics.mean(values)
    half = 1.96 * statistics.stdev(values) / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean": mean,
        "lo": mean - half,
        "hi": mean + half,
        "wins": sum(1 for v in values if v > 0),
        "losses": sum(1 for v in values if v < 0),
    }


def verdict(stat: dict) -> str:
    if stat["lo"] > 0:
        return "EARNS"
    if stat["hi"] < 0:
        return "HARMS"
    return "no effect"


def by_seed(payload: dict, key: str) -> dict[int, float]:
    return {
        int(r["seed"]): float(r[METRIC])
        for r in payload["arms"][key]["per_seed"]
        if r.get(METRIC) is not None
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)

    report = {"schema": "tiebreak_design-ladder-v1", "contexts": [], "verdicts": {}}
    tally: dict[str, dict[str, int]] = {}

    for dataset in DATASETS:
        path = run / "results" / ("%s.json" % dataset)
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        for anchor in ANCHORS:
            anchor_seeds = by_seed(payload, "anchor_" + anchor)
            rows = []
            for variant, label in LADDER:
                key = "tiebreak_%s_%s" % (anchor, variant)
                if key not in payload["arms"]:
                    continue
                cur = by_seed(payload, key)
                shared = sorted(set(cur) & set(anchor_seeds))
                cumulative = paired([cur[s] - anchor_seeds[s] for s in shared])

                parent = PARENT.get(variant)
                if parent is None:
                    index = [v for v, _ in LADDER].index(variant)
                    parent = LADDER[index - 1][0] if index else None
                incremental = None
                if parent is not None:
                    pkey = "tiebreak_%s_%s" % (anchor, parent)
                    if pkey in payload["arms"]:
                        prev = by_seed(payload, pkey)
                        both = sorted(set(cur) & set(prev))
                        incremental = paired([cur[s] - prev[s] for s in both])
                        note = verdict(incremental)
                        tally.setdefault(variant, {}).setdefault(note, 0)
                        tally[variant][note] += 1
                rows.append(
                    {
                        "variant": variant,
                        "label": label,
                        "parent": parent,
                        "mean_acc": statistics.mean([cur[s] for s in shared]),
                        "cumulative": cumulative,
                        "incremental": incremental,
                    }
                )
            report["contexts"].append(
                {"dataset": dataset, "anchor": anchor, "rows": rows}
            )

    report["verdicts"] = tally
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")

    for context in report["contexts"]:
        print("\n### %s / %s" % (context["dataset"], context["anchor"]))
        print(
            "%-40s %9s %10s %22s %10s"
            % ("component", "acc", "vs scorer", "incremental [95% CI]", "verdict")
        )
        for row in context["rows"]:
            inc = row["incremental"]
            if inc is None:
                print(
                    "%-40s %9.3f %+10.3f %22s %10s"
                    % (row["label"], row["mean_acc"], row["cumulative"]["mean"], "-", "-")
                )
            else:
                print(
                    "%-40s %9.3f %+10.3f  %+7.3f [%+.3f,%+.3f] %10s"
                    % (
                        row["label"],
                        row["mean_acc"],
                        row["cumulative"]["mean"],
                        inc["mean"],
                        inc["lo"],
                        inc["hi"],
                        verdict(inc),
                    )
                )

    if tally:
        print("\n=== does each component earn its place? (%d contexts scored) ===" % len(report["contexts"]))
        for variant, _ in LADDER:
            counts = tally.get(variant)
            if counts:
                print(
                    "%-40s earns=%d  no-effect=%d  harms=%d"
                    % (
                        variant,
                        counts.get("EARNS", 0),
                        counts.get("no effect", 0),
                        counts.get("HARMS", 0),
                    )
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
