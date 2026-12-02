"""Analyze episode-count, fold, salt, and leave-one-episode-out selectors."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from analyze_exact_multiscore import METRICS, paired


DATASETS = ("cifar100", "cub200", "miniimagenet")
SETTINGS = (
    "ep03", "ep06", "ep12", "off101", "off211", "salt_a", "salt_b",
    "loo0", "loo1", "loo2", "loo3", "loo4", "loo5",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    report = {
        "schema": "tiebreak_selector-stability-analysis-v1",
        "anchor": "unchanged BiMC-Ens",
        "canonical_setting": "ep06",
        "target_results_may_not_replace_canonical_selector": True,
        "datasets": {},
        "integrity": {"anchor_invariant": True, "all_inputs_complete": True},
    }
    lines = [
        "# Base-only selector stability",
        "",
        "The canonical six-episode selector remains frozen. Other rows test sensitivity to episode count, deterministic folds, alternate salts, and leaving out each canonical pseudo-episode.",
        "",
        "| Dataset | Setting | Episodes | Source indices | K | eta | Pseudo gain | Pseudo coverage | Target Avg delta (95% CI) | W/T/L | Final delta | Hinc delta |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        dataset_record = {}
        anchor_signature = None
        values = []
        for setting in SETTINGS:
            operating_path = (
                run / "operating" / setting / (dataset + "_bimc_ens.json")
            )
            operating = json.loads(operating_path.read_text())
            result_path = run / "results" / setting / (dataset + ".json")
            payload = json.loads(result_path.read_text())
            if (
                payload.get("completed_seeds") != list(range(1, 21))
                or not payload.get("integrity", {}).get("all_pass")
            ):
                report["integrity"]["all_inputs_complete"] = False
                raise RuntimeError("invalid selector result %s" % result_path)
            anchor = payload["arms"]["anchor_bimc_ens"]
            method = payload["arms"]["tiebreak_bimc_ens"]
            signature = [
                (row["seed"], row["avg"], row["final"])
                for row in anchor["per_seed"]
            ]
            if anchor_signature is None:
                anchor_signature = signature
            elif signature != anchor_signature:
                report["integrity"]["anchor_invariant"] = False
                raise RuntimeError("BiMC-Ens anchor changed across selectors")
            contrasts = {
                metric: paired(method["per_seed"], anchor["per_seed"], metric)
                for metric in METRICS
            }
            best = operating["best"]
            isolation = operating["isolation_audit"]
            record = {
                "episodes": int(operating["episodes"]),
                "episode_salt": operating.get("episode_salt", "canonical"),
                "episode_offset": int(operating.get("episode_offset", 0)),
                "source_episode_indices": isolation.get(
                    "source_episode_indices", list(range(int(operating["episodes"])))
                ),
                "K": int(operating["public_config"]["K"]),
                "eta": float(operating["public_config"]["eta"]),
                "pseudo_accuracy_improvement": float(
                    best["acc_selector"]["accuracy_improvement"]
                ),
                "pseudo_shortlist_truth_coverage": float(
                    best["shortlist_truth_coverage"]
                ),
                "paired_tiebreak_minus_anchor": contrasts,
            }
            dataset_record[setting] = record
            values.append(contrasts["avg"]["mean"])
            avg = contrasts["avg"]
            lines.append(
                "| %s | %s | %d | %s | %d | %.6f | %+.4f | %.4f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f |"
                % (
                    dataset,
                    setting,
                    record["episodes"],
                    ",".join(map(str, record["source_episode_indices"])),
                    record["K"],
                    record["eta"],
                    record["pseudo_accuracy_improvement"],
                    record["pseudo_shortlist_truth_coverage"],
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
        configurations = Counter(
            (row["K"], round(row["eta"], 6)) for row in dataset_record.values()
        )
        canonical_gain = dataset_record["ep06"]["paired_tiebreak_minus_anchor"]["avg"]["mean"]
        dataset_record["summary"] = {
            "selection_frequency": [
                {"K": key[0], "eta_rounded": key[1], "count": count}
                for key, count in configurations.most_common()
            ],
            "target_gain_range": [min(values), max(values)],
            "canonical_target_gain": canonical_gain,
            "descriptive_oracle_minus_canonical": max(values) - canonical_gain,
        }
        report["datasets"][dataset] = dataset_record
    report["all_pass"] = all(report["integrity"].values())
    lines.extend(["", "The descriptive oracle is reported only as selector regret; it is not a valid way to choose the submitted operating point.", ""])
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
