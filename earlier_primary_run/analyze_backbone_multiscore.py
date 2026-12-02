"""Analyze the prospective representation-complete miniImageNet ladder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_exact_multiscore import METRICS, aggregate_behavior, paired
from multiscore_anchors import ANCHORS, DISPLAY_NAMES


BACKBONES = (
    ("rn101", "ResNet-101"),
    ("vitb32", "ViT-B/32"),
    ("vitb16", "ViT-B/16"),
    ("vitl14", "ViT-L/14"),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    result = {
        "schema": "tiebreak_backbone-multiscore-analysis-v1",
        "dataset": "miniimagenet",
        "paired_unit": "support seed",
        "backbones": {},
        "all_pass": True,
    }
    lines = [
        "# Representation-complete TIEBREAK backbone ladder",
        "",
        (
            "Every row uses image features, class text, descriptions, and comparative "
            "prompts encoded by the named OpenAI CLIP model. Each scorer receives a "
            "backbone-specific base-only derivation of TIEBREAK `(K, eta)`."
        ),
        "",
        "| Backbone | Scorer | K | eta | Scorer Avg | +TIEBREAK Avg | Delta (95% paired CI) | W/T/L | Final delta | NovelF delta | Hinc delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, display in BACKBONES:
        path = run_dir / "results" / (tag + ".json")
        payload = json.loads(path.read_text())
        if (
            payload.get("schema")
            != "tiebreak_compact-multiscore-exact-eval-v1"
            or payload.get("dataset") != "miniimagenet"
            or payload.get("completed_seeds") != list(range(1, 21))
            or not payload.get("integrity", {}).get("all_pass")
            or not payload.get("prospective_backbone_sensitivity")
        ):
            raise RuntimeError("invalid/incomplete backbone result: %s" % path)
        record = {
            "display_name": display,
            "representation": payload["representation"],
            "backbone_bundle": payload["backbone_bundle"],
            "scorers": {},
        }
        for name in ANCHORS:
            anchor = payload["arms"]["anchor_" + name]
            method = payload["arms"]["tiebreak_" + name]
            contrasts = {
                metric: paired(method["per_seed"], anchor["per_seed"], metric)
                for metric in METRICS
            }
            scorer = {
                "display_name": DISPLAY_NAMES[name],
                "public_config": {
                    "K": int(method["config"]["K"]),
                    "eta": float(method["config"]["eta"]),
                },
                "anchor_mean_avg": float(anchor["mean_avg"]),
                "tiebreak_mean_avg": float(method["mean_avg"]),
                "paired_tiebreak_minus_anchor": contrasts,
                "behavior": aggregate_behavior(method["per_seed"]),
            }
            record["scorers"][name] = scorer
            avg = contrasts["avg"]
            lines.append(
                "| %s | %s | %d | %.6f | %.3f | %.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f | %+.3f |"
                % (
                    display,
                    DISPLAY_NAMES[name],
                    scorer["public_config"]["K"],
                    scorer["public_config"]["eta"],
                    anchor["mean_avg"],
                    method["mean_avg"],
                    avg["mean"],
                    avg["ci95"][0],
                    avg["ci95"][1],
                    avg["wins"],
                    avg["ties"],
                    avg["losses"],
                    contrasts["final"]["mean"],
                    contrasts["novel_final"]["mean"],
                    contrasts["harm_avg"]["mean"],
                )
            )
        result["backbones"][tag] = record

    bridge_manifest = run_dir / "bundles" / "vitb16.json"
    bridge = json.loads(bridge_manifest.read_text()).get(
        "bridge_to_canonical_vitb16", {}
    )
    result["vitb16_bridge_to_canonical"] = bridge
    lines.extend(
        [
            "",
            "The ViT-B/16 row is regenerated through the common ladder path. Its tensor bridge to the canonical deployed artifacts is recorded in the JSON and bundle manifest; it is not silently substituted for the canonical main result.",
            "",
        ]
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    print("wrote %s and %s" % (output, markdown), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
