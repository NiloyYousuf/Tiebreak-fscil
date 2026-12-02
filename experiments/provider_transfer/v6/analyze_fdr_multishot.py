"""Analyze the matched FDR and FDR+TIEBREAK multi-shot campaign."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
SHOTS = (1, 5, 10, 20)
METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")
T19 = 2.093024054408263


def paired(method: list[dict], anchor: list[dict], metric: str) -> dict:
    values = [
        float(right[metric]) - float(left[metric])
        for right, left in zip(method, anchor)
    ]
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    output = {
        "schema": "venue-fdr-matched-multishot-analysis-v1",
        "paired_unit": "support seed",
        "reconstruction_status": "matched_not_source_parity",
        "datasets": {},
        "integrity": {"all_cells_complete": True, "all_cells_pass": True},
    }
    lines = [
        "# Matched FDR multi-shot results",
        "",
        "FDR is a disclosed matched reconstruction because the official release omits its class-description/keyword assets. Every contrast is paired on 20 canonical support seeds.",
        "",
        "| Dataset | Shots | K | eta | FDR Avg | +TIEBREAK Avg | Delta Avg (95% CI) | W/T/L | FDR Final | +TIEBREAK Final | Delta Final |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    asset_hashes = {}
    for dataset in DATASETS:
        cells = {}
        dataset_asset_hash = None
        for shots in SHOTS:
            path = run / "results" / ("k%d" % shots) / (dataset + ".json")
            payload = json.loads(path.read_text())
            if payload.get("completed_seeds") != list(range(1, 21)):
                output["integrity"]["all_cells_complete"] = False
                raise RuntimeError("incomplete cell %s" % path)
            if not payload.get("integrity", {}).get("all_pass"):
                output["integrity"]["all_cells_pass"] = False
                raise RuntimeError("failed cell %s" % path)
            asset_hash = payload["integrity"].get("fdr_asset_sha256")
            if dataset_asset_hash is None:
                dataset_asset_hash = asset_hash
            elif dataset_asset_hash != asset_hash:
                raise RuntimeError("FDR text asset changed across shots: %s" % dataset)
            anchor = payload["arms"]["anchor_fdr"]
            method = payload["arms"]["tiebreak_fdr"]
            contrasts = {
                metric: paired(method["per_seed"], anchor["per_seed"], metric)
                for metric in METRICS
            }
            cell = {
                "K": int(method["config"]["K"]),
                "eta": float(method["config"]["eta"]),
                "fdr": {
                    "avg": float(anchor["mean_avg"]),
                    "final": float(anchor["mean_final"]),
                    "base_final": float(anchor["mean_base_final"]),
                    "novel_final": float(anchor["mean_novel_final"]),
                    "harm_avg": float(anchor["mean_harm_avg"]),
                },
                "fdr_tiebreak": {
                    "avg": float(method["mean_avg"]),
                    "final": float(method["mean_final"]),
                    "base_final": float(method["mean_base_final"]),
                    "novel_final": float(method["mean_novel_final"]),
                    "harm_avg": float(method["mean_harm_avg"]),
                },
                "paired_tiebreak_minus_fdr": contrasts,
                "result": str(path.resolve()),
            }
            cells[str(shots)] = cell
            avg = contrasts["avg"]
            lines.append(
                "| %s | %d | %d | %.6f | %.3f | %.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %.3f | %.3f | %+.3f |"
                % (
                    dataset,
                    shots,
                    cell["K"],
                    cell["eta"],
                    cell["fdr"]["avg"],
                    cell["fdr_tiebreak"]["avg"],
                    avg["mean"],
                    avg["ci95"][0],
                    avg["ci95"][1],
                    avg["wins"],
                    avg["ties"],
                    avg["losses"],
                    cell["fdr"]["final"],
                    cell["fdr_tiebreak"]["final"],
                    contrasts["final"]["mean"],
                )
            )
        output["datasets"][dataset] = cells
        asset_hashes[dataset] = dataset_asset_hash
    output["asset_sha256"] = asset_hashes
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (out, markdown), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
