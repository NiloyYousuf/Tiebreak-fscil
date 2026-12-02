"""Paired analysis for the predeclared compact-TIEBREAK design-control suite."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from derive_design_multiscore import DESIGN_ANCHORS
from design_tiebreak import SPECS as DESIGN_SPECS
from multiscore_anchors import DISPLAY_NAMES
from run_exact_multiscore import parse_seeds


DATASETS = ("cifar100", "cub200", "miniimagenet")
METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")
T19 = 2.093024054408263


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


def paired(left: list[dict], right: list[dict], metric: str) -> dict:
    values = [float(a[metric]) - float(b[metric]) for a, b in zip(left, right)]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    half = T19 * math.sqrt(variance / len(values))
    return {
        "mean": mean,
        "ci95": [mean - half, mean + half],
        "wins": sum(value > 0 for value in values),
        "ties": sum(value == 0 for value in values),
        "losses": sum(value < 0 for value in values),
        "values": values,
    }


def key(name: str, variant: str) -> str:
    return "tiebreak_%s_%s" % (name, variant)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument("--anchors", default=",".join(DESIGN_ANCHORS))
    parser.add_argument("--variants", default=",".join(DESIGN_SPECS))
    args = parser.parse_args()
    if args.shots < 1:
        parser.error("shots must be positive")
    seeds = parse_seeds(args.seeds)
    if len(seeds) != 20:
        parser.error("paired analysis currently requires exactly 20 support seeds")
    try:
        anchor_names = parse_names(args.anchors, DESIGN_ANCHORS, "anchors")
        variant_names = parse_names(args.variants, DESIGN_SPECS, "variants")
    except ValueError as error:
        parser.error(str(error))
    if "canonical" not in variant_names:
        parser.error("variants must include canonical")
    report = {
        "schema": "tiebreak_design-multiscore-analysis-v1",
        "paired_unit": "support seed",
        "datasets": {},
        "shots": int(args.shots),
        "seeds": seeds,
        "selected_anchors": list(anchor_names),
        "selected_variants": list(variant_names),
        "all_integrity_pass": True,
    }
    lines = [
        "# Matched compact-TIEBREAK design controls",
        "",
        "Every arm has an independently base-derived `(K, eta)`. `vs anchor` asks whether that arm helps; `vs canonical` asks whether replacing the submitted structural choice helps or harms.",
        "",
        "| Dataset | Scorer | Design arm | K | eta | Delta Avg vs anchor (95% CI) | W/T/L | Delta Avg vs canonical | Delta Final vs canonical | Delta Hinc vs canonical |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        path = Path(args.input_dir) / (dataset + ".json")
        payload = json.loads(path.read_text())
        if payload.get("schema") != "tiebreak_design-multiscore-exact-eval-v1":
            raise RuntimeError("invalid schema: %s" % path)
        if int(payload.get("shots", -1)) != int(args.shots):
            raise RuntimeError("shot-count mismatch: %s" % path)
        if payload.get("selected_anchors") != list(anchor_names):
            raise RuntimeError("anchor-selection mismatch: %s" % path)
        if payload.get("selected_variants") != list(variant_names):
            raise RuntimeError("variant-selection mismatch: %s" % path)
        if payload.get("completed_seeds") != seeds:
            raise RuntimeError("incomplete result: %s" % path)
        if not payload.get("integrity", {}).get("all_pass"):
            report["all_integrity_pass"] = False
            raise RuntimeError("integrity failure: %s" % path)
        dataset_record = {}
        for name in anchor_names:
            anchor = payload["arms"]["anchor_" + name]
            canonical = payload["arms"][key(name, "canonical")]
            scorer_record = {}
            for variant in variant_names:
                spec = DESIGN_SPECS[variant]
                arm = payload["arms"][key(name, variant)]
                versus_anchor = {
                    metric: paired(arm["per_seed"], anchor["per_seed"], metric)
                    for metric in METRICS
                }
                versus_canonical = {
                    metric: paired(arm["per_seed"], canonical["per_seed"], metric)
                    for metric in METRICS
                }
                scorer_record[variant] = {
                    "question": spec.question,
                    "public_config": {
                        "K": int(arm["config"]["K"]),
                        "eta": float(arm["config"]["eta"]),
                    },
                    "mean_metrics": {
                        field: arm[field]
                        for field in (
                            "mean_avg",
                            "mean_final",
                            "mean_base_final",
                            "mean_novel_final",
                            "mean_harm_avg",
                            "mean_pd",
                        )
                    },
                    "paired_arm_minus_anchor": versus_anchor,
                    "paired_arm_minus_canonical": versus_canonical,
                    "behavior": arm["behavior"],
                    "diagnostics": arm["diagnostics"],
                }
                avg = versus_anchor["avg"]
                lines.append(
                    "| %s | %s | %s | %d | %.6f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f | %+.3f |"
                    % (
                        dataset,
                        DISPLAY_NAMES[name],
                        variant,
                        arm["config"]["K"],
                        arm["config"]["eta"],
                        avg["mean"],
                        avg["ci95"][0],
                        avg["ci95"][1],
                        avg["wins"],
                        avg["ties"],
                        avg["losses"],
                        versus_canonical["avg"]["mean"],
                        versus_canonical["final"]["mean"],
                        versus_canonical["harm_avg"]["mean"],
                    )
                )
            dataset_record[name] = scorer_record
        report["datasets"][dataset] = dataset_record
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (output, markdown), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
