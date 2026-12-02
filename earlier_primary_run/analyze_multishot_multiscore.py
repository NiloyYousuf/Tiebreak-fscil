"""Analyze matched fixed-transfer and re-derived compact-TIEBREAK shot sweeps."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from multiscore_anchors import ANCHORS, DISPLAY_NAMES
from final_tiebreak import METHOD_REVISION, VARIANTS as FINAL_VARIANTS
from variant_bridge import validate_variant


SHOTS = (1, 3, 5, 10, 15, 20)
DATASETS = ("cifar100", "cub200", "miniimagenet")
METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")
T19 = 2.093024054408263


def paired(method_rows: list[dict], anchor_rows: list[dict], metric: str) -> dict:
    values = [
        float(method[metric]) - float(anchor[metric])
        for method, anchor in zip(method_rows, anchor_rows)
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


def load_cell(path: Path, shots: int, operating_shots: int) -> dict:
    payload = json.loads(path.read_text())
    if payload.get("schema") != "tiebreak_compact-multiscore-exact-eval-v1":
        raise RuntimeError("invalid schema: %s" % path)
    if payload.get("completed_seeds") != list(range(1, 21)):
        raise RuntimeError("incomplete seeds: %s" % path)
    if int(payload.get("shots", -1)) != int(shots):
        raise RuntimeError("target-shot mismatch: %s" % path)
    if int(payload.get("operating_shots", -1)) != int(operating_shots):
        raise RuntimeError("operating-shot mismatch: %s" % path)
    if not payload.get("integrity", {}).get("all_pass"):
        raise RuntimeError("integrity failure: %s" % path)
    if len(payload["integrity"].get("support_manifests", [])) != 20:
        raise RuntimeError("support-manifest audit is incomplete: %s" % path)
    variant = validate_variant(payload.get("variant", ""))
    if (
        variant in FINAL_VARIANTS
        and payload["integrity"].get("final_method_revision") != METHOD_REVISION
    ):
        raise RuntimeError("final method revision mismatch: %s" % path)
    return payload


def exact_anchor_match(left: dict, right: dict, name: str) -> bool:
    return left["arms"]["anchor_" + name]["per_seed"] == right["arms"][
        "anchor_" + name
    ]["per_seed"]


def summarize(payload: dict, name: str) -> dict:
    anchor = payload["arms"]["anchor_" + name]
    method = payload["arms"]["tiebreak_" + name]
    return {
        "display_name": DISPLAY_NAMES[name],
        "public_config": {
            "K": int(method["config"]["K"]),
            "eta": float(method["config"]["eta"]),
        },
        "anchor": {
            key: anchor[key]
            for key in (
                "mean_avg",
                "mean_final",
                "mean_base_final",
                "mean_novel_final",
                "mean_harm_avg",
                "mean_pd",
            )
        },
        "tiebreak": {
            key: method[key]
            for key in (
                "mean_avg",
                "mean_final",
                "mean_base_final",
                "mean_novel_final",
                "mean_harm_avg",
                "mean_pd",
            )
        },
        "paired_tiebreak_minus_anchor": {
            metric: paired(method["per_seed"], anchor["per_seed"], metric)
            for metric in METRICS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    report = {
        "schema": "tiebreak_compact-multiscore-multishot-analysis-v1",
        "paired_unit": "support seed",
        "shots": list(SHOTS),
        "protocols": {
            "fixed5": "target support changes; five-shot (K, eta) remain frozen",
            "rederived": "(K, eta) independently re-derived at the target shot count",
        },
        "zero_shot_control": {},
        "datasets": {},
        "integrity": {
            "fixed_and_rederived_anchors_exact": True,
            "clip_zero_shot_anchor_support_invariant": True,
            "five_shot_protocols_exact": True,
        },
    }
    observed_variants = set()
    lines = [
        "# Exact six-scorer compact-TIEBREAK shot sweep",
        "",
        "All rows use matched 20-seed support manifests. `fixed5` transfers the five-shot `(K, eta)`; `rederived` selects them again from base-only pseudo-FSCIL episodes at the stated shot count.",
        "",
        "| Dataset | Shots | Protocol | Scorer | K | eta | Anchor Avg | +TIEBREAK Avg | Delta Avg (95% CI) | W/T/L | Delta Final | Delta BaseF | Delta NovelF | Delta Hinc |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        cells = {}
        clip_reference = None
        for shots in SHOTS:
            fixed = load_cell(
                run / "results" / "fixed5" / ("k%d" % shots) / (dataset + ".json"),
                shots,
                5,
            )
            rederived = load_cell(
                run / "results" / "rederived" / ("k%d" % shots) / (dataset + ".json"),
                shots,
                shots,
            )
            observed_variants.update((fixed["variant"], rederived["variant"]))
            if fixed["variant"] != rederived["variant"]:
                raise RuntimeError(
                    "fixed/re-derived variant mismatch: %s k=%d" % (dataset, shots)
                )
            for name in ANCHORS:
                if not exact_anchor_match(fixed, rederived, name):
                    report["integrity"]["fixed_and_rederived_anchors_exact"] = False
                    raise RuntimeError(
                        "protocol anchor mismatch: %s k=%d %s" % (dataset, shots, name)
                    )
            clip_rows = rederived["arms"]["anchor_clip_zeroshot"]["per_seed"]
            if clip_reference is None:
                clip_reference = clip_rows
            elif clip_rows != clip_reference:
                report["integrity"]["clip_zero_shot_anchor_support_invariant"] = False
                raise RuntimeError("CLIP zero-shot changed with support size: %s" % dataset)
            cells[str(shots)] = {}
            for protocol, payload in (("fixed5", fixed), ("rederived", rederived)):
                cells[str(shots)][protocol] = {}
                for name in ANCHORS:
                    record = summarize(payload, name)
                    cells[str(shots)][protocol][name] = record
                    delta = record["paired_tiebreak_minus_anchor"]
                    avg = delta["avg"]
                    lines.append(
                        "| %s | %d | %s | %s | %d | %.6f | %.3f | %.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f | %+.3f | %+.3f |"
                        % (
                            dataset,
                            shots,
                            protocol,
                            DISPLAY_NAMES[name],
                            record["public_config"]["K"],
                            record["public_config"]["eta"],
                            record["anchor"]["mean_avg"],
                            record["tiebreak"]["mean_avg"],
                            avg["mean"],
                            avg["ci95"][0],
                            avg["ci95"][1],
                            avg["wins"],
                            avg["ties"],
                            avg["losses"],
                            delta["final"]["mean"],
                            delta["base_final"]["mean"],
                            delta["novel_final"]["mean"],
                            delta["harm_avg"]["mean"],
                        )
                    )
            if shots == 5:
                for name in ANCHORS:
                    if (
                        fixed["arms"]["tiebreak_" + name]["per_seed"]
                        != rederived["arms"]["tiebreak_" + name]["per_seed"]
                    ):
                        report["integrity"]["five_shot_protocols_exact"] = False
                        raise RuntimeError("five-shot protocol mismatch: %s %s" % (dataset, name))
        report["datasets"][dataset] = cells
        clip = rederived["arms"]["anchor_clip_zeroshot"]
        report["zero_shot_control"][dataset] = {
            "defined_scorer": "clip_zeroshot",
            "mean_avg": clip["mean_avg"],
            "mean_final": clip["mean_final"],
            "note": (
                "support-free scorer control; support-dependent scorers and TIEBREAK "
                "are undefined at zero shots and are reported N/A"
            ),
        }
    if len(observed_variants) != 1:
        raise RuntimeError("multishot campaign mixed method variants")
    report["variant"] = observed_variants.pop()
    report["method_revision"] = (
        METHOD_REVISION if report["variant"] in FINAL_VARIANTS else None
    )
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
