"""Export one audited exact arm into manuscript-ready data and a compact report."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


TCRIT20 = 2.093
LABELS = {
    "cifar100": "CIFAR-100",
    "cub200": "CUB-200",
    "miniimagenet": "miniImageNet",
}
PREFIX = {"cifar100": "cifar", "cub200": "cub", "miniimagenet": "mini"}


def mean(values):
    return sum(values) / len(values)


def ci(values):
    center = mean(values)
    variance = sum((value - center) ** 2 for value in values) / (len(values) - 1)
    half = TCRIT20 * math.sqrt(variance / len(values))
    return center, center - half, center + half


def summary(rows):
    keys = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")
    return {key: mean([float(row[key]) for row in rows]) for key in keys}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--figures", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    result_dir = Path(args.results)
    figure_dir = Path(args.figures)
    figure_dir.mkdir(parents=True, exist_ok=True)

    report = {"schema": "tiebreak_selected-export-v1", "arm": args.arm, "datasets": {}}
    for dataset in ("cifar100", "cub200", "miniimagenet"):
        payload = json.loads((result_dir / (dataset + ".json")).read_text())
        if len(payload.get("completed_seeds", [])) != 20:
            raise RuntimeError("%s is incomplete" % dataset)
        arms = payload["arms"]
        if args.arm not in arms:
            raise KeyError("%s missing from %s" % (args.arm, dataset))
        anchor = arms["anchor_bimc_exact"]["per_seed"]
        method = arms[args.arm]["per_seed"]
        if [row["seed"] for row in anchor] != [row["seed"] for row in method]:
            raise RuntimeError("paired seed mismatch for %s" % dataset)
        diffs = [float(a["avg"]) - float(b["avg"]) for a, b in zip(method, anchor)]
        delta, lo, hi = ci(diffs)
        wtl = [sum(value > 0 for value in diffs), sum(value == 0 for value in diffs),
               sum(value < 0 for value in diffs)]
        behavior = {
            key: sum(int(row["behavior"][key]) for row in method)
            for key in ("queries", "changed", "rescued", "harmed")
        }
        behavior["net_repairs"] = behavior["rescued"] - behavior["harmed"]
        report["datasets"][dataset] = {
            "label": LABELS[dataset],
            "anchor": summary(anchor),
            "method": summary(method),
            "paired_avg": {"mean": delta, "ci95": [lo, hi], "wtl": wtl},
            "sessions_anchor": [mean(list(values)) for values in zip(*[row["sessions"] for row in anchor])],
            "sessions_method": [mean(list(values)) for values in zip(*[row["sessions"] for row in method])],
            "config": arms[args.arm]["config"],
            "behavior": behavior,
        }
        for suffix, rows in (("bimc", anchor), ("tiebreak", method)):
            sessions = list(zip(*[row["sessions"] for row in rows]))
            lines = ["x y lo hi"]
            for index, values in enumerate(sessions):
                center, low, high = ci([float(value) for value in values])
                lines.append("%d %.9f %.9f %.9f" % (index, center, low, high))
            (figure_dir / ("sess_%s_%s.dat" % (PREFIX[dataset], suffix))).write_text(
                "\n".join(lines) + "\n"
            )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1) + "\n")
    print("wrote %s and six session data files" % report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
