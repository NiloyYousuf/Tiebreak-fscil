"""Analyze predeclared target-diagnostic sweeps of compact TIEBREAK's two knobs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_exact_multiscore import METRICS, aggregate_behavior, paired
from multiscore_anchors import ANCHORS, DISPLAY_NAMES


DATASETS = ("cifar100", "cub200", "miniimagenet")
SETTINGS = (
    "k002", "k005", "k010", "k015", "k020", "k030", "k040", "kall",
    "e000", "e025", "e050", "e075", "e100", "e125", "e150", "e200",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    report = {
        "schema": "tiebreak_operating-sensitivity-analysis-v2",
        "diagnostic_only": True,
        "target_result_may_not_select_operating_point": True,
        "eta_zero_interpretation": (
            "zero-strength identity: eta is zero and shortlist rankings reproduce "
            "the unchanged scorer exactly"
        ),
        "settings": {},
        "integrity": {
            "anchors_invariant_across_settings": True,
            "eta_zero_calibration_weight_exactly_zero": True,
            "eta_zero_prediction_identity": True,
            "all_inputs_complete": True,
        },
    }
    lines = [
        "# Compact TIEBREAK operating sensitivity (target diagnostic only)",
        "",
        "These predeclared sweeps visualize sensitivity. The submitted `(K, eta)` remains the base-only-selected value regardless of this target diagnostic.",
        "`e000` sets the correction strength to zero while retaining the frozen `K`; its predictions are required to reproduce the unchanged scorer exactly.",
        "",
        "| Setting | Dataset | Scorer | K | eta | Delta Avg (95% CI) | W/T/L | Delta Final | Delta Hinc | Truth-in-shortlist |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    anchor_reference = {}
    for setting in SETTINGS:
        setting_record = {}
        for dataset in DATASETS:
            path = run / "results" / setting / (dataset + ".json")
            payload = json.loads(path.read_text())
            if (
                payload.get("schema")
                != "tiebreak_compact-multiscore-exact-eval-v1"
                or payload.get("completed_seeds") != list(range(1, 21))
                or not payload.get("integrity", {}).get("all_pass")
            ):
                report["integrity"]["all_inputs_complete"] = False
                raise RuntimeError("invalid sensitivity result %s" % path)
            dataset_record = {}
            for name in ANCHORS:
                anchor = payload["arms"]["anchor_" + name]
                method = payload["arms"]["tiebreak_" + name]
                key = (dataset, name)
                signature = [
                    (row["seed"], row["avg"], row["final"])
                    for row in anchor["per_seed"]
                ]
                if key not in anchor_reference:
                    anchor_reference[key] = signature
                elif signature != anchor_reference[key]:
                    report["integrity"]["anchors_invariant_across_settings"] = False
                    raise RuntimeError("anchor changed in sensitivity sweep: %s %s" % key)
                contrasts = {
                    metric: paired(method["per_seed"], anchor["per_seed"], metric)
                    for metric in METRICS
                }
                behavior = aggregate_behavior(method["per_seed"])
                if setting == "e000" and abs(float(method["config"]["eta"])) > 1e-12:
                    report["integrity"][
                        "eta_zero_calibration_weight_exactly_zero"
                    ] = False
                    raise RuntimeError("eta=0 was not applied for %s %s" % key)
                if setting == "e000":
                    zero_changed = all(
                        int(row.get("behavior", {}).get("changed", -1)) == 0
                        for row in method["per_seed"]
                    )
                    sessions_exact = all(
                        method_row["sessions"] == anchor_row["sessions"]
                        for method_row, anchor_row in zip(
                            method["per_seed"], anchor["per_seed"]
                        )
                    )
                    if not zero_changed or not sessions_exact:
                        report["integrity"]["eta_zero_prediction_identity"] = False
                        raise RuntimeError(
                            "eta=0 did not reproduce anchor predictions for %s %s"
                            % key
                        )
                record = {
                    "K": int(method["config"]["K"]),
                    "eta": float(method["config"]["eta"]),
                    "paired_tiebreak_minus_anchor": contrasts,
                    "behavior": behavior,
                }
                dataset_record[name] = record
                avg = contrasts["avg"]
                lines.append(
                    "| %s | %s | %s | %d | %.6f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f | %.4f |"
                    % (
                        setting,
                        dataset,
                        DISPLAY_NAMES[name],
                        record["K"],
                        record["eta"],
                        avg["mean"],
                        avg["ci95"][0],
                        avg["ci95"][1],
                        avg["wins"],
                        avg["ties"],
                        avg["losses"],
                        contrasts["final"]["mean"],
                        contrasts["harm_avg"]["mean"],
                        behavior["shortlist_truth_coverage"],
                    )
                )
            setting_record[dataset] = dataset_record
        report["settings"][setting] = setting_record
    report["all_pass"] = all(report["integrity"].values())
    lines.extend(["", "`kall` uses the full currently seen class set; its stored integer is clipped session-wise by the deployed implementation.", ""])
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    print("wrote %s and %s" % (output, markdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
