#!/usr/bin/env python3
"""Summarize the consumed-split TIEBREAK failure diagnosis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    root = Path(args.input_dir)
    contexts = []
    for dataset in DATASETS:
        for anchor in ANCHORS:
            path = root / f"{dataset}_{anchor}.json"
            payload = json.loads(path.read_text())
            if not (
                payload.get("schema")
                == "tiebreak_consumed-split-failure-diagnostic-v1"
                and payload.get("dataset") == dataset
                and payload.get("anchor") == anchor
                and payload.get("fit_episode_indices") == list(range(6))
                and payload.get("diagnostic_episode_indices")
                == list(range(1201, 1207))
                and payload.get("fit_diagnostic_disjoint") is True
            ):
                raise RuntimeError(f"invalid failure diagnostic: {path}")
            guarded = next(
                row
                for row in payload["same_split_refit_diagnostic_ceiling"]
                if row["kind"] == "soft_inverse_margin" and row["value"] == 1.0
            )
            gain = float(guarded["accuracy"]) - float(
                payload["accuracy"]["incumbent"]
            )
            rescued = payload["events"]["rescued"]
            harmed = payload["events"]["harmed"]
            contexts.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "guarded_gain_fraction": gain,
                    "rescued_balanced_mass": rescued["balanced_mass"],
                    "harmed_balanced_mass": harmed["balanced_mass"],
                    "rescued_median_anchor_margin": rescued[
                        "anchor_margin_quantiles"
                    ]["0.5"],
                    "harmed_median_anchor_margin": harmed[
                        "anchor_margin_quantiles"
                    ]["0.5"],
                }
            )
    gains = [row["guarded_gain_fraction"] for row in contexts]
    report = {
        "schema": "tiebreak_consumed-split-failure-diagnostic-summary-v1",
        "selection_authority": False,
        "diagnostic_only": True,
        "confidence_rule": "correction multiplier 1/(1+m), standardized anchor top-1/top-2 margin m",
        "global_confidence_scale": 1.0,
        "macro_gain_fraction": sum(gains) / len(gains),
        "macro_gain_percentage_points": 100.0 * sum(gains) / len(gains),
        "positive_contexts": sum(value > 0.0 for value in gains),
        "contexts": contexts,
        "warning": (
            "The same diagnostic split refits eta and therefore only motivates "
            "a frozen hypothesis; it cannot promote the confidence rule."
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    lines = [
        "# Consumed-split TIEBREAK failure diagnosis",
        "",
        "This evidence is diagnostic only and has no method-selection authority.",
        "",
        "| Dataset | Scorer | Guarded gain (point) | Rescue margin median | Harm margin median |",
        "|---|---|---:|---:|---:|",
    ]
    for row in contexts:
        lines.append(
            "| %s | %s | %+.4f | %.4f | %.4f |"
            % (
                row["dataset"],
                row["anchor"],
                100.0 * row["guarded_gain_fraction"],
                row["rescued_median_anchor_margin"],
                row["harmed_median_anchor_margin"],
            )
        )
    lines.extend(
        [
            "",
            "Macro diagnostic gain: **%+.4f point**, positive in **%d/9** contexts."
            % (report["macro_gain_percentage_points"], report["positive_contexts"]),
        ]
    )
    Path(args.markdown).write_text("\n".join(lines) + "\n")
    print(
        "macro=%+.6fpp wins=%d/9"
        % (report["macro_gain_percentage_points"], report["positive_contexts"]),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
