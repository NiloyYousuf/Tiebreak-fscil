"""Aggregate class, margin, truth-rank, transition, seed, and session failures."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from core import ROOT, SPECS
from multiscore_anchors import ANCHORS, DISPLAY_NAMES


DATASETS = ("cifar100", "cub200", "miniimagenet")
EVENT_FIELDS = (
    "queries",
    "anchor_correct",
    "method_correct",
    "changed",
    "rescued",
    "harmed",
    "truth_in_shortlist",
    "truth_outside_shortlist",
)


def empty_events() -> dict:
    return {field: 0 for field in EVENT_FIELDS}


def add_events(target: dict, source: dict) -> None:
    for field in EVENT_FIELDS:
        target[field] += int(source.get(field, 0))


def finalize_events(record: dict) -> dict:
    queries = max(int(record["queries"]), 1)
    return {
        **record,
        "anchor_accuracy": record["anchor_correct"] / queries,
        "method_accuracy": record["method_correct"] / queries,
        "accuracy_delta": (record["method_correct"] - record["anchor_correct"]) / queries,
        "net_repairs": record["rescued"] - record["harmed"],
        "shortlist_truth_coverage": record["truth_in_shortlist"] / queries,
    }


def aggregate_group(sessions: list[dict], group: str) -> dict:
    rows: dict[str, dict] = defaultdict(empty_events)
    for session in sessions:
        for key, value in session["rich_profile"][group].items():
            add_events(rows[str(key)], value)
    return {key: finalize_events(value) for key, value in rows.items()}


def class_names(dataset: str) -> list[str]:
    payload = torch.load(
        ROOT / SPECS[dataset]["pair_cache"], map_location="cpu", weights_only=False
    )
    return list(map(str, payload["class_names"]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    source = Path(args.input_dir)
    report = {
        "schema": "tiebreak_rich-failure-analysis-v1",
        "descriptive_target_strata_only": True,
        "datasets": {},
        "all_pass": True,
    }
    lines = [
        "# TIEBREAK failure profile",
        "",
        "Strata are descriptive and never feed back into `(K, eta)` or prompt selection. Margin and correction deciles are equal-mass within each session.",
        "",
        "| Dataset | Scorer | Queries | Changed | Rescued | Harmed | Net repairs | Truth outside K | Worst seed delta | Negative seeds | Worst class (delta) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for dataset in DATASETS:
        path = source / (dataset + ".json")
        payload = json.loads(path.read_text())
        if (
            payload.get("completed_seeds") != list(range(1, 21))
            or not payload.get("integrity", {}).get("all_pass")
            or not payload.get("rich_failure_profile")
        ):
            raise RuntimeError("invalid rich failure artifact %s" % path)
        names = class_names(dataset)
        dataset_record = {}
        for scorer in ANCHORS:
            anchor_rows = payload["arms"]["anchor_" + scorer]["per_seed"]
            method_rows = payload["arms"]["tiebreak_" + scorer]["per_seed"]
            sessions = [
                session
                for row in method_rows
                for session in row["behavior"]["sessions"]
            ]
            if not sessions or any("rich_profile" not in row for row in sessions):
                raise RuntimeError("missing rich strata for %s %s" % (dataset, scorer))
            classes = aggregate_group(sessions, "class")
            for class_id, record in classes.items():
                record["class_id"] = int(class_id)
                record["class_name"] = names[int(class_id)]
            class_values = list(classes.values())
            worst_classes = sorted(
                class_values, key=lambda row: (row["accuracy_delta"], -row["queries"])
            )[:10]
            best_classes = sorted(
                class_values, key=lambda row: (-row["accuracy_delta"], -row["queries"])
            )[:10]
            margin = aggregate_group(sessions, "anchor_margin_decile")
            correction = aggregate_group(sessions, "correction_magnitude_decile")
            truth_rank = aggregate_group(sessions, "truth_rank")
            transitions = aggregate_group(sessions, "transition")
            transition_values = []
            for key, value in transitions.items():
                source_id, target_id = map(int, key.split(">"))
                transition_values.append(
                    {
                        **value,
                        "source_id": source_id,
                        "source_name": names[source_id],
                        "target_id": target_id,
                        "target_name": names[target_id],
                    }
                )
            top_rescues = sorted(
                transition_values, key=lambda row: (-row["rescued"], -row["queries"])
            )[:20]
            top_harms = sorted(
                transition_values, key=lambda row: (-row["harmed"], -row["queries"])
            )[:20]

            seed_deltas = [
                float(method["avg"]) - float(anchor["avg"])
                for method, anchor in zip(method_rows, anchor_rows)
            ]
            session_seed = []
            total = empty_events()
            for seed_row in method_rows:
                for session in seed_row["behavior"]["sessions"]:
                    add_events(total, session["rich_profile"]["summary"])
                    session_seed.append(
                        {
                            "seed": int(seed_row["seed"]),
                            "task": int(session["task"]),
                            "queries": int(session["queries"]),
                            "rescued": int(session["rescued"]),
                            "harmed": int(session["harmed"]),
                            "accuracy_delta": 100.0
                            * (int(session["rescued"]) - int(session["harmed"]))
                            / max(int(session["queries"]), 1),
                        }
                    )
            total = finalize_events(total)
            record = {
                "overall": total,
                "per_class": classes,
                "worst_classes": worst_classes,
                "best_classes": best_classes,
                "anchor_margin_decile": margin,
                "correction_magnitude_decile": correction,
                "truth_rank": truth_rank,
                "top_rescue_transitions": top_rescues,
                "top_harm_transitions": top_harms,
                "seed_deltas": seed_deltas,
                "minimum_seed_delta": min(seed_deltas),
                "maximum_seed_delta": max(seed_deltas),
                "negative_seed_count": sum(value < 0 for value in seed_deltas),
                "session_seed_heatmap": session_seed,
            }
            dataset_record[scorer] = record
            worst = worst_classes[0]
            lines.append(
                "| %s | %s | %d | %d | %d | %d | %+d | %d | %+.3f | %d | %s (%+.3f) |"
                % (
                    dataset,
                    DISPLAY_NAMES[scorer],
                    total["queries"],
                    total["changed"],
                    total["rescued"],
                    total["harmed"],
                    total["net_repairs"],
                    total["truth_outside_shortlist"],
                    min(seed_deltas),
                    record["negative_seed_count"],
                    worst["class_name"],
                    100.0 * worst["accuracy_delta"],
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
