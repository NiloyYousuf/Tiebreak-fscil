"""Compare two cold processes and summarize runtime/resource scaling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiscore_anchors import ANCHORS, DISPLAY_NAMES
from variant_bridge import validate_variant


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    first = json.loads(Path(args.first).read_text())
    second = json.loads(Path(args.second).read_text())
    for label, payload in (("first", first), ("second", second)):
        if (
            payload.get("schema") != "tiebreak_runtime-invariance-audit-v2"
            or not payload.get("all_pass")
            or not payload.get("query_batch_prediction_exact")
        ):
            raise RuntimeError("invalid %s runtime audit" % label)
    first_variant = validate_variant(first.get("variant", ""))
    second_variant = validate_variant(second.get("variant", ""))
    if first_variant != second_variant:
        raise RuntimeError(
            "runtime audits used different variants: %r versus %r"
            % (first_variant, second_variant)
        )
    if set(first["datasets"]) != set(second["datasets"]):
        raise RuntimeError("runtime audits covered different dataset sets")
    tolerance = float(first["float32_correction_atol"])
    if float(second["float32_correction_atol"]) != tolerance:
        raise RuntimeError("runtime audits used different float32 tolerances")
    observed_max = max(
        float(block["max_query_batch_correction_abs"])
        for payload in (first, second)
        for block in payload["datasets"].values()
    )
    report = {
        "schema": "tiebreak_runtime-invariance-analysis-v2",
        "variant": first_variant,
        "query_batch_prediction_exact": True,
        "query_batch_correction_float32_atol": tolerance,
        "max_query_batch_correction_abs": observed_max,
        "query_batch_correction_within_atol": observed_max <= tolerance,
        "cold_process_prediction_exact": True,
        "datasets": {},
        "all_pass": observed_max <= tolerance,
    }
    lines = [
        "# Compact TIEBREAK runtime and invariance",
        "",
        "Timings are warm medians on one RTX 3090 after scorer scores and pair moments are available. Two independent Python processes audit cold-restart prediction identity. Predictions are also required to be exactly invariant to query order and batching; float32 correction values are checked within an absolute tolerance of `%.0e` (observed maximum `%.3g`)."
        % (tolerance, observed_max),
        "",
        "| Dataset | Scorer | Median session ms | Median queries/s | Peak allocated MiB | Cold restart exact |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset, block in first["datasets"].items():
        other = second["datasets"][dataset]
        dataset_record = {
            "retained_feature_state_bytes": block["retained_feature_state_bytes"],
            "encoded_pair_tensor_bytes": block["encoded_pair_tensor_bytes"],
            "asset_file_bytes": block["asset_file_bytes"],
            "scorers": {},
        }
        for name in ANCHORS:
            exact = (
                block["prediction_sha256"][name]
                == other["prediction_sha256"][name]
            )
            if not exact:
                report["cold_process_prediction_exact"] = False
                report["all_pass"] = False
            rows = block["scorers"][name]
            times = sorted(row["median_runtime_seconds"] for row in rows)
            rates = sorted(row["queries_per_second"] for row in rows)
            peaks = [row["peak_cuda_bytes"] for row in rows]
            middle = len(times) // 2
            median_time = times[middle]
            median_rate = rates[middle]
            record = {
                "median_session_seconds": median_time,
                "median_queries_per_second": median_rate,
                "peak_cuda_bytes": max(peaks),
                "cold_restart_prediction_exact": exact,
                "session_scaling": rows,
            }
            dataset_record["scorers"][name] = record
            lines.append(
                "| %s | %s | %.3f | %.1f | %.1f | %s |"
                % (
                    dataset,
                    DISPLAY_NAMES[name],
                    1000.0 * median_time,
                    median_rate,
                    max(peaks) / (1024.0 * 1024.0),
                    "yes" if exact else "no",
                )
            )
        report["datasets"][dataset] = dataset_record
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (output, markdown))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
