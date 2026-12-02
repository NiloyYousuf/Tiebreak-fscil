"""Derive every gate-free simplification candidate from labelled base rows."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

import arms as ARMS
import derive as engine
from core import Bundle
from variants import VARIANTS, config, names, nu_grid


K_GRID = [2, 5, 10, 15, 20, 30, 40]


def _always_open(rec, _unused_q):
    """Return an all-one gate while reusing E032's audited eta solvers."""
    return torch.ones_like(rec["margin"]).unsqueeze(1)


def _remove_gate_placeholder(best, trace):
    """Delete the inert engine placeholder from the public operating record."""
    best = copy.deepcopy(best)
    trace = copy.deepcopy(trace)
    best.pop("q", None)
    for row in trace:
        row.pop("q", None)
    policy = best.get("selection_policy", {})
    policy["tie_break"] = "smaller shortlist, then lower nuD"
    best["selection_policy"] = policy
    return best, trace


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--variants", default=",".join(names()))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    requested = [value.strip() for value in args.variants.split(",") if value.strip()]
    unknown = sorted(set(requested) - set(VARIANTS))
    if unknown:
        raise KeyError("unknown variants: %s" % unknown)

    started = time.time()
    # Match the frozen legacy pair loader, including its documented CUB
    # source-class fallback for absent directed prompt cells.
    bundle = Bundle(args.dataset, need_maps=False, fill_missing_pair=True)
    anchor = ARMS.matched_bimc_anchor(args.dataset)

    # E032's collectors already compute TIEBREAK factors with gate='open'.  Its
    # solvers normally apply a stored margin gate; replacing this one internal
    # function makes the derivation genuinely gate-free.  The singleton value
    # below is only a dictionary key required by the audited engine and is
    # removed from every saved operating record.
    engine._gate_of = _always_open
    records = {}
    for name in requested:
        dcfg = config(args.dataset, name)
        free = ("N",) if dcfg.get("roles") in ("shared", "novel_only") else ("N", "B")
        best, trace = engine.derive(
            bundle,
            anchor,
            dcfg,
            K_GRID,
            nu_grid(name),
            [0.5],
            free=free,
            R=args.episodes,
            shots=args.shots,
            criterion="acc",
        )
        best, trace = _remove_gate_placeholder(best, trace)
        selected = best["acc_selector"]
        records[name] = {
            "question": VARIANTS[name]["question"],
            "tiebreak_structure": dict(dcfg),
            "free_strengths": list(free),
            "search": {"K": K_GRID, "nuD": nu_grid(name)},
            "best": best,
            "grid_size": len(trace),
            "trace": sorted(trace, key=lambda row: -row["acc_selector"]["acc"]),
        }
        print(
            "dataset=%s variant=%s K=%s nuD=%.1f etaN=%.8f etaB=%.8f "
            "base_acc=%.6f improvement=%+.6f"
            % (
                args.dataset,
                name,
                best["K"],
                best["nuD"],
                selected["etaN"],
                selected["etaB"],
                selected["acc"],
                selected["acc_improvement"],
            ),
            flush=True,
        )

    payload = {
        "schema": "tiebreak_gatefree-derivation-v1",
        "dataset": args.dataset,
        "information_boundary": (
            "labelled base rows and base-only pseudo-FSCIL episodes only; "
            "no target query, target label, target support, or target-session statistic"
        ),
        "anchor": dict(anchor),
        "gate": "absent from derivation and deployment",
        "episodes": args.episodes,
        "shots": args.shots,
        "variants": records,
        "runtime_seconds": time.time() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=1) + "\n")
    print("wrote %s" % output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
