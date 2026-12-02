#!/usr/bin/env python3
"""Analyze ULA-on-NCM, TIEBREAK, and their composition on matched FSCIL rows."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ula_anchor import ULA_SOURCE_COMMIT, ULA_SOURCE_REPOSITORY


DATASETS = ("cifar100", "cub200", "miniimagenet")
SHOTS = (1, 5, 10, 20)
ANCHORS = ("cosine_ncm", "ula_ncm", "ula_ncm_readme")
SEEDS = list(range(1, 21))
METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg")
T19 = 2.093024054408263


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


def contrast(payload: dict, left: str, right: str) -> dict:
    a = payload["arms"][left]["per_seed"]
    b = payload["arms"][right]["per_seed"]
    if [row["seed"] for row in a] != SEEDS or [row["seed"] for row in b] != SEEDS:
        raise RuntimeError("seed identity mismatch")
    return {metric: paired(a, b, metric) for metric in METRICS}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--variant", default="canonical")
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    report = {
        "schema": "tiebreak_ula-ncm-transfer-analysis-v1",
        "scope": (
            "released ULA Algorithm 1 transferred to the matched cosine-NCM "
            "logits; not an official SAVC reproduction"
        ),
        "source_repository": ULA_SOURCE_REPOSITORY,
        "source_commit": ULA_SOURCE_COMMIT,
        "primary_temperature": 4.0,
        "sensitivity_temperature": 16.0,
        "temperature_selection": (
            "4.0 is the public CLI default; 16.0 is the README command; neither "
            "is target-selected"
        ),
        "paired_unit": "support seed",
        "variant": args.variant,
        "datasets": {},
    }
    lines = [
        "# ULA-on-NCM matched transfer and TIEBREAK composition",
        "",
        "ULA is the released fixed inference rule applied to temperature-scaled cosine-NCM logits. This is a matched transfer, not an official SAVC reproduction. `T=4` is primary (public CLI default); `T=16` is a predeclared README sensitivity.",
        "",
        "| Dataset | Shots | Contrast | Delta Avg [95% CI] | W/T/L | Delta NovelF | Delta H-inc |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        report["datasets"][dataset] = {}
        for shots in SHOTS:
            path = run / "results" / ("k%d" % shots) / (dataset + ".json")
            payload = json.loads(path.read_text())
            if (
                payload.get("schema") != "tiebreak_compact-multiscore-exact-eval-v1"
                or payload.get("completed_seeds") != SEEDS
                or int(payload.get("shots", -1)) != shots
                or int(payload.get("operating_shots", -1)) != shots
                or payload.get("variant") != args.variant
                or payload.get("integrity", {}).get("all_pass") is not True
            ):
                raise RuntimeError("invalid ULA transfer result: %s" % path)
            expected = {
                "anchor_cosine_ncm",
                "tiebreak_cosine_ncm",
                "anchor_ula_ncm",
                "tiebreak_ula_ncm",
                "anchor_ula_ncm_readme",
                "tiebreak_ula_ncm_readme",
            }
            if not expected.issubset(payload.get("arms", {})):
                raise RuntimeError("ULA result is missing a declared arm: %s" % path)
            contrasts = {
                "ULA(T=4) - NCM": contrast(
                    payload, "anchor_ula_ncm", "anchor_cosine_ncm"
                ),
                "ULA(T=4)+TIEBREAK - ULA(T=4)": contrast(
                    payload, "tiebreak_ula_ncm", "anchor_ula_ncm"
                ),
                "ULA(T=4)+TIEBREAK - NCM+TIEBREAK": contrast(
                    payload, "tiebreak_ula_ncm", "tiebreak_cosine_ncm"
                ),
                "ULA(T=16) - NCM": contrast(
                    payload, "anchor_ula_ncm_readme", "anchor_cosine_ncm"
                ),
                "ULA(T=16)+TIEBREAK - ULA(T=16)": contrast(
                    payload, "tiebreak_ula_ncm_readme", "anchor_ula_ncm_readme"
                ),
            }
            report["datasets"][dataset][str(shots)] = {
                "path": str(path.resolve()),
                "contrasts": contrasts,
            }
            for label, record in contrasts.items():
                avg = record["avg"]
                lines.append(
                    "| %s | %d | %s | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f |"
                    % (
                        dataset,
                        shots,
                        label,
                        avg["mean"], avg["ci95"][0], avg["ci95"][1],
                        avg["wins"], avg["ties"], avg["losses"],
                        record["novel_final"]["mean"],
                        record["harm_avg"]["mean"],
                    )
                )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=1) + "\n")
    temporary.replace(output)
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    temporary_markdown = markdown.with_suffix(markdown.suffix + ".tmp")
    temporary_markdown.write_text("\n".join(lines) + "\n")
    temporary_markdown.replace(markdown)
    print("wrote %s and %s" % (output, markdown), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
