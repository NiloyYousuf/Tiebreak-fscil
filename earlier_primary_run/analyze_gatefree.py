"""Paired analysis for the exact gate-free TIEBREAK simplification suite."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


TCRIT = {
    2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
    7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228,
    12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131,
    17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093,
}


def mean(values):
    return sum(values) / len(values)


def paired(values):
    n = len(values)
    center = mean(values)
    if n == 1:
        half = None
    else:
        var = sum((value - center) ** 2 for value in values) / (n - 1)
        se = math.sqrt(var / n)
        half = TCRIT.get(n, 1.96) * se
    return {
        "mean": center,
        "ci95": [None, None] if half is None else [center - half, center + half],
        "wtl": [
            sum(value > 0 for value in values),
            sum(value == 0 for value in values),
            sum(value < 0 for value in values),
        ],
        "n": n,
    }


def contrast(arms, first, second, metric="avg"):
    a = arms[first]["per_seed"]
    b = arms[second]["per_seed"]
    if [row["seed"] for row in a] != [row["seed"] for row in b]:
        raise RuntimeError("seed mismatch: %s versus %s" % (first, second))
    record = paired([float(x[metric]) - float(y[metric]) for x, y in zip(a, b)])
    record.update(first=first, second=second, metric=metric)
    return record


def arm_summary(record):
    rows = record["per_seed"]
    metrics = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")
    out = {key: mean([float(row[key]) for row in rows]) for key in metrics}
    sessions = list(zip(*[row["sessions"] for row in rows]))
    out["sessions"] = [mean([float(value) for value in session]) for session in sessions]
    out["config"] = record["config"]
    if rows and "behavior" in rows[0]:
        totals = {
            key: sum(int(row["behavior"][key]) for row in rows)
            for key in ("queries", "changed", "rescued", "harmed")
        }
        totals["net_repairs"] = totals["rescued"] - totals["harmed"]
        out["behavior"] = totals
    return out


def fmt(record):
    lo, hi = record["ci95"]
    ci = "[NA,NA]" if lo is None else "[%+.3f,%+.3f]" % (lo, hi)
    return "%+.3f %s; %d/%d/%d" % (
        record["mean"], ci, *record["wtl"]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--md-out", required=True)
    args = parser.parse_args()
    source = Path(args.results)
    datasets = {}
    declared = (
        ("full_gatefree", "anchor_bimc_exact"),
        ("no_agreement", "anchor_bimc_exact"),
        ("no_reliability", "anchor_bimc_exact"),
        ("no_shrinkage", "anchor_bimc_exact"),
        ("shared_strength", "anchor_bimc_exact"),
        ("lean_shared", "anchor_bimc_exact"),
        ("lean_shared_no_shrinkage", "anchor_bimc_exact"),
        ("minimal", "anchor_bimc_exact"),
        ("lean_pooled", "anchor_bimc_exact"),
        ("lean_pooled_no_shrinkage", "anchor_bimc_exact"),
        ("novel_only", "anchor_bimc_exact"),
        ("novel_only_no_agreement", "anchor_bimc_exact"),
        ("novel_only_no_reliability", "anchor_bimc_exact"),
        ("novel_only_no_agreement_no_shrinkage", "anchor_bimc_exact"),
        ("novel_only_clean", "anchor_bimc_exact"),
        ("novel_only_pooled_clean", "anchor_bimc_exact"),
        ("full_gatefree", "no_agreement"),
        ("full_gatefree", "no_reliability"),
        ("full_gatefree", "no_shrinkage"),
        ("full_gatefree", "shared_strength"),
        ("lean_shared", "full_gatefree"),
        ("lean_shared_no_shrinkage", "full_gatefree"),
        ("minimal", "full_gatefree"),
        ("lean_pooled", "full_gatefree"),
        ("lean_pooled_no_shrinkage", "full_gatefree"),
        ("novel_only", "full_gatefree"),
        ("novel_only_no_agreement", "full_gatefree"),
        ("novel_only_no_reliability", "full_gatefree"),
        ("novel_only_no_agreement_no_shrinkage", "full_gatefree"),
        ("novel_only_clean", "full_gatefree"),
        ("novel_only_pooled_clean", "full_gatefree"),
        ("novel_only", "novel_only_no_agreement"),
        ("novel_only", "novel_only_no_reliability"),
        ("novel_only_no_agreement", "novel_only_no_agreement_no_shrinkage"),
        ("novel_only_no_agreement_no_shrinkage", "novel_only_clean"),
        ("full_gatefree", "fixed_no_agreement"),
        ("full_gatefree", "fixed_no_reliability"),
        ("full_gatefree", "fixed_no_shrinkage"),
        ("full_gatefree", "fixed_shared_strength"),
        ("full_gatefree", "fixed_pooled_variance"),
    )
    for path in sorted(source.glob("*.json")):
        payload = json.loads(path.read_text())
        if payload.get("schema") != "tiebreak_gatefree-exact-eval-v1":
            continue
        if len(payload.get("completed_seeds", [])) != 20:
            raise RuntimeError("incomplete dataset: %s" % path)
        arms = payload["arms"]
        missing = sorted({name for pair in declared for name in pair} - set(arms))
        if missing:
            raise RuntimeError("%s missing arms: %s" % (path, missing))
        summaries = {name: arm_summary(record) for name, record in arms.items()}
        contrasts = {
            "%s__minus__%s" % pair: contrast(arms, *pair)
            for pair in declared
        }
        # Preserve class-group and final contrasts for every independently
        # derived candidate against the anchor.
        decomposed = {}
        for name in (
            "full_gatefree", "no_agreement", "no_reliability", "no_shrinkage",
            "shared_strength", "lean_shared", "lean_shared_no_shrinkage",
            "minimal", "lean_pooled", "lean_pooled_no_shrinkage", "novel_only",
            "novel_only_no_agreement", "novel_only_no_reliability",
            "novel_only_no_agreement_no_shrinkage", "novel_only_clean",
            "novel_only_pooled_clean",
        ):
            decomposed[name] = {
                metric: contrast(arms, name, "anchor_bimc_exact", metric)
                for metric in ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")
            }
        datasets[payload["dataset"]] = {
            "source": str(path),
            "anchor_score_function": payload["anchor_score_function"],
            "summaries": summaries,
            "contrasts": contrasts,
            "decomposed_vs_anchor": decomposed,
        }

    if set(datasets) != {"cifar100", "cub200", "miniimagenet"}:
        raise RuntimeError("expected all three datasets, found %s" % sorted(datasets))
    report = {"schema": "tiebreak_gatefree-analysis-v1", "datasets": datasets}
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=1) + "\n")

    lines = [
        "# Exact gate-free TIEBREAK simplification",
        "",
        "All values are paired 20-seed changes in session-average accuracy (percentage points).",
        "Positive favors the method left of `minus`. No candidate is selected automatically.",
        "",
    ]
    for dataset in ("cifar100", "cub200", "miniimagenet"):
        row = datasets[dataset]
        lines.extend(["## %s" % dataset, "", "### Operating/means", "",
                      "| Arm | Avg | Final | BaseF | NovelF | Harm |", "|---|---:|---:|---:|---:|---:|"])
        for name, values in row["summaries"].items():
            lines.append("| %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                name, values["avg"], values["final"], values["base_final"],
                values["novel_final"], values["harm_avg"],
            ))
        lines.extend(["", "### Paired contrasts", "", "| Contrast | Difference [95% CI]; W/T/L |", "|---|---:|"])
        for name, values in row["contrasts"].items():
            lines.append("| %s | %s |" % (name.replace("__minus__", " minus "), fmt(values)))
        lines.append("")
    md_path = Path(args.md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (json_path, md_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
