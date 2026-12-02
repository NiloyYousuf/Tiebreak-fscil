"""Analyze all identities and counts in the prospective prompt-member study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_exact_multiscore import METRICS, paired
from multiscore_anchors import ANCHORS, DISPLAY_NAMES


SUBSETS = ("m1", "m2", "m3", "m12", "m13", "m23", "m123")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    report = {
        "schema": "tiebreak_pair-member-multiscore-analysis-v1",
        "dataset": "miniimagenet",
        "backbone": "prospectively regenerated OpenAI CLIP ViT-B/16",
        "subsets": {},
        "identity_summary": {},
        "all_pass": True,
    }
    lines = [
        "# Comparative-prompt member identity and count",
        "",
        "All three singletons, all three two-member subsets, and the full mean are retained. No target result selects a preferred member.",
        "",
        "| Subset | Scorer | K | eta | Scorer Avg | +TIEBREAK Avg | Delta Avg (95% CI) | W/T/L | Delta Final | Delta Hinc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_scorer = {name: [] for name in ANCHORS}
    for subset in SUBSETS:
        path = run / "results" / (subset + ".json")
        payload = json.loads(path.read_text())
        if (
            payload.get("schema")
            != "tiebreak_compact-multiscore-exact-eval-v1"
            or payload.get("completed_seeds") != list(range(1, 21))
            or not payload.get("integrity", {}).get("all_pass")
            or not payload.get("prompt_member_sensitivity")
        ):
            raise RuntimeError("invalid prompt-member result: %s" % path)
        subset_record = {}
        for name in ANCHORS:
            anchor = payload["arms"]["anchor_" + name]
            method = payload["arms"]["tiebreak_" + name]
            contrasts = {
                metric: paired(method["per_seed"], anchor["per_seed"], metric)
                for metric in METRICS
            }
            record = {
                "K": int(method["config"]["K"]),
                "eta": float(method["config"]["eta"]),
                "anchor_mean_avg": float(anchor["mean_avg"]),
                "tiebreak_mean_avg": float(method["mean_avg"]),
                "paired_tiebreak_minus_anchor": contrasts,
            }
            subset_record[name] = record
            by_scorer[name].append((subset, contrasts["avg"]["mean"]))
            avg = contrasts["avg"]
            lines.append(
                "| %s | %s | %d | %.6f | %.3f | %.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f |"
                % (
                    subset,
                    DISPLAY_NAMES[name],
                    record["K"],
                    record["eta"],
                    anchor["mean_avg"],
                    method["mean_avg"],
                    avg["mean"],
                    avg["ci95"][0],
                    avg["ci95"][1],
                    avg["wins"],
                    avg["ties"],
                    avg["losses"],
                    contrasts["final"]["mean"],
                    contrasts["harm_avg"]["mean"],
                )
            )
        report["subsets"][subset] = subset_record
    for name, rows in by_scorer.items():
        singleton = [value for subset, value in rows if subset in {"m1", "m2", "m3"}]
        pairs = [value for subset, value in rows if subset in {"m12", "m13", "m23"}]
        report["identity_summary"][name] = {
            "singleton_mean": sum(singleton) / len(singleton),
            "singleton_min": min(singleton),
            "singleton_max": max(singleton),
            "two_member_mean": sum(pairs) / len(pairs),
            "two_member_min": min(pairs),
            "two_member_max": max(pairs),
            "full_mean": dict(rows)["m123"],
        }
    lines.extend(["", "Ranges summarize sensitivity; they are not used to choose a submitted prompt member.", ""])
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
