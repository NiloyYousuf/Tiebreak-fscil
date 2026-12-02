#!/usr/bin/env python3
"""Audit hardened selector traces and primary evaluation/config consistency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = (
    "clip_zeroshot",
    "cosine_ncm",
    "teen",
    "shared_lda",
    "bimc_sgl",
    "bimc_ens",
)
VALIDATION = "exact per-row correctness vector"
ALGORITHM = "exact deployment-stable affine interval sweep"
SELECTION_DOMAIN = "eta=0 plus deployment-representable open affine regions"


def read(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise RuntimeError("expected JSON object: %s" % path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-derived", required=True)
    parser.add_argument("--primary-results", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    derived = Path(args.primary_derived)
    results = Path(args.primary_results)
    rows = []
    trace_rows = 0
    reconciliations = []
    all_vectors_validated = True
    all_configs_exact = True
    for dataset in DATASETS:
        result = read(results / (dataset + ".json"))
        for anchor in ANCHORS:
            path = derived / (dataset + "_" + anchor + ".json")
            derivation = read(path)
            public = derivation.get("public_config", {})
            evaluated = result.get("arms", {}).get("tiebreak_" + anchor, {}).get(
                "config", {}
            )
            exact = (
                public.get("K") == evaluated.get("K")
                and public.get("eta") == evaluated.get("eta")
            )
            all_configs_exact &= exact
            trace = derivation.get("trace", [])
            trace_valid = bool(trace)
            for trace_row in trace:
                selector = trace_row.get("acc_selector", {})
                valid = (
                    selector.get("algorithm") == ALGORITHM
                    and selector.get("selection_domain") == SELECTION_DOMAIN
                    and selector.get("deployment_validation") == VALIDATION
                )
                trace_valid &= valid
                trace_rows += 1
                steps = int(selector.get("deployment_neighbor_steps", 0))
                if steps:
                    reconciliations.append(
                        {
                            "dataset": dataset,
                            "anchor": anchor,
                            "K": int(trace_row["K"]),
                            "initial_mismatches": int(
                                selector["deployment_initial_mismatches"]
                            ),
                            "neighbor_steps": steps,
                            "selected": int(trace_row["K"]) == int(public["K"]),
                        }
                    )
            all_vectors_validated &= trace_valid
            rows.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "derived_public_config": public,
                    "evaluated_public_config": {
                        "K": evaluated.get("K"),
                        "eta": evaluated.get("eta"),
                    },
                    "exact_match": exact,
                    "trace_rows": len(trace),
                    "all_trace_vectors_validated": trace_valid,
                }
            )
    report = {
        "schema": "tiebreak_selector-hardening-audit-v1",
        "all_primary_public_configs_exact": all_configs_exact,
        "all_trace_vectors_validated": all_vectors_validated,
        "primary_configurations": len(rows),
        "selector_trace_rows": trace_rows,
        "float_reconciliations": reconciliations,
        "selected_config_reconciliations": sum(
            int(row["selected"]) for row in reconciliations
        ),
        "rows": rows,
    }
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(destination)
    print(json.dumps({key: report[key] for key in (
        "all_primary_public_configs_exact",
        "all_trace_vectors_validated",
        "primary_configurations",
        "selector_trace_rows",
        "selected_config_reconciliations",
    )}, indent=2))
    return 0 if all_configs_exact and all_vectors_validated else 1


if __name__ == "__main__":
    raise SystemExit(main())
