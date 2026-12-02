#!/usr/bin/env python3
"""Paired rho simplification audit on labelled-base pseudo-episodes only.

Uses the frozen v5 episode builder, scorers, Student-t densities and selector
outputs. Both variants share the exact scorer rows and query projections.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--canonical", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--anchor", required=True)
    p.add_argument("--conditions", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--memory-fraction", type=float, default=0.85)
    args = p.parse_args()
    root = args.root.resolve()
    os.environ["BIMC_ROOT"] = str(args.canonical)
    sys.path.insert(0, str(root / "code_v5"))
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    from core import Bundle, novel_prototype, DERIVED
    import derive as episodes
    from multiscore_anchors import episode_anchor_config, pseudo_anchor_scores
    from final_tiebreak import (FinalTIEBREAKConfig, FinalQueryProjections, build_final_structure,
                              build_final_query_projections, apply_final_tiebreak)
    protocol_path = root / "simplify/PROTOCOL_20261125.json"
    protocol = json.loads(protocol_path.read_text())
    conditions = args.conditions.split(",")
    assert set(conditions) <= set(protocol["conditions"])
    assert args.anchor in protocol["scorers"] and args.dataset in protocol["datasets"]
    assert not (args.anchor == "fecam" and "clean1" in conditions)
    operating_path = root / "simplify/operating.json"
    operating = json.loads(operating_path.read_text())
    variants = [protocol["incumbent"], protocol["candidate"]]
    configs = {}
    for condition in conditions:
        shots = "1" if condition == "clean1" else "5"
        configs[condition] = {v: FinalTIEBREAKConfig(variant=v, **operating[v][args.dataset][args.anchor][shots])
                              for v in variants}
    started = time.time()
    with torch.no_grad():
        bundle = Bundle(args.dataset, need_maps=False, fill_missing_pair=True)
        deleted_test_rows = len(bundle.test_f)
        del bundle.test_f
        del bundle.test_y
        # Keep original row IDs (they seed frozen scorer sub-splits), while
        # poisoning every inaccessible future-class training feature.
        future = bundle.tr_y >= bundle.nb
        bundle.train_f[future] = float("nan")
        anchor_config = episode_anchor_config(args.dataset, args.anchor)
        output = {"schema": "arbiter-rho-base-audit-v1", "dataset": args.dataset,
                  "anchor": args.anchor, "variants": variants, "conditions": {},
                  "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                  "operating_sha256": hashlib.sha256(operating_path.read_bytes()).hexdigest(),
                  "integrity": {"target_test_rows_deleted": deleted_test_rows,
                                "future_training_rows_poisoned": int(future.sum()),
                                "only_labelled_base_ids": True, "paired_query_rows": True,
                                "query_support_disjoint": True, "bounded_corrections": True,
                                "base_pair_gaps_preserved": True, "session_zero_identity": True},
                  "complete": False}
        args.out.parent.mkdir(parents=True, exist_ok=True)

        def save():
            temporary = args.out.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(output, indent=1))
            temporary.replace(args.out)

        def support_rows(episode, shots):
            g = torch.Generator().manual_seed(episodes._seed(bundle.ds, episode))
            n_pb = max(1, int(round(bundle.nb * bundle.nb / bundle.ncls)))
            per = max(1, (bundle.nb - n_pb) // bundle.nsessions)
            n_pb = bundle.nb - per * bundle.nsessions
            permutation = torch.randperm(bundle.nb, generator=g)
            base = sorted(permutation[:n_pb].tolist())
            groups = [sorted(permutation[n_pb + i * per:n_pb + (i + 1) * per].tolist())
                      for i in range(bundle.nsessions)]
            rows = {}
            for group in groups:
                for c in group:
                    candidates = (bundle.tr_y == c).nonzero(as_tuple=True)[0]
                    pick = torch.randperm(len(candidates), generator=g)[:shots]
                    rows[c] = candidates[pick.to(candidates.device)]
            return base, groups, rows

        for episode in protocol["validation_episodes"]:
            episodes._EPI_CACHE.clear()
            clean = episodes.build_episode(bundle, episode, anchor_config, shots=5)
            base, groups, supports = support_rows(episode, 5)
            originals = {c: bundle.train_f[rows].clone() for c, rows in supports.items()}
            for session in clean:
                assert bool((session["ids"] < bundle.nb).all())
                for c, block, is_base in zip(session["ids"].tolist(), session["lab"], session["isb"].tolist()):
                    if not is_base:
                        assert torch.equal(block, originals[c]), "support-row reconstruction mismatch"
            for condition in conditions:
                for c, rows in supports.items():
                    bundle.train_f[rows] = originals[c]
                if condition == "clean5":
                    stream = clean
                elif condition == "clean1":
                    episodes._EPI_CACHE.clear()
                    stream = episodes.build_episode(bundle, episode, anchor_config, shots=1)
                else:
                    for task, group in enumerate(groups, 1):
                        for position, c in enumerate(group):
                            rows = supports[c]
                            if condition == "duplicate_one":
                                bundle.train_f[rows[-1]] = originals[c][0]
                            elif condition == "cross_class_one":
                                donor = group[(position + 1) % len(group)]
                                bundle.train_f[rows[-1]] = originals[donor][0]
                            elif condition == "base_mismatch_one":
                                slot = len(base) + (task - 1) * len(group) + position
                                donor = base[(slot + task) % len(base)]
                                zero = clean[0]
                                block = zero["lab"][zero["ids"].tolist().index(donor)]
                                bundle.train_f[rows[-1]] = block[0]
                            elif condition == "antipodal_outlier_one":
                                bundle.train_f[rows[-1]] = torch.nn.functional.normalize(-originals[c][:-1].mean(0), dim=0)
                            elif condition != "drop_one":
                                raise ValueError(condition)
                    episodes._EPI_CACHE.clear()
                    stream = episodes.build_episode(bundle, episode, anchor_config,
                                                    shots=4 if condition == "drop_one" else 5)
                    # A dropped training support is not reassigned to a query.
                    for session, reference in zip(stream, clean):
                        session["qrows"] = reference["qrows"]
                        session["qy"] = reference["qy"]
                        assert torch.equal(session["pb_rows"], reference["pb_rows"])
                values = {v: [] for v in variants}
                anchor_values = []
                for session in stream:
                    ids, labels = session["ids"], session["qy"]
                    assert bool((ids < bundle.nb).all()) and bool((labels < bundle.nb).all())
                    qrows = session["qrows"]
                    used_supports = torch.cat([rows[:1] if condition == "clean1" else rows
                                               for rows in supports.values()])
                    assert not bool(torch.isin(qrows, used_supports).any())
                    assert not bool(torch.isin(qrows, session["pb_rows"]).any())
                    query = bundle.train_f[qrows]
                    assert bool(torch.isfinite(query).all())
                    scores = pseudo_anchor_scores(args.anchor, bundle, query, session)
                    structure = build_final_structure(bundle.H_all[ids][:, ids], bundle.text_names[ids],
                                                          session["lab"], session["isb"], variant=variants[0])
                    counts = torch.bincount(labels, minlength=bundle.nb).double()
                    right = {v: torch.zeros(bundle.nb, device=query.device, dtype=torch.float64)
                             for v in variants + ["anchor"]}
                    width = max(min(configs[condition][v].K, len(ids)) for v in variants)
                    chunk = min(len(query), max(512, int(1600000 / max(width * width, 1))))
                    # Keep the frozen full-bank GEMM dimensions. Slice its
                    # output to bound the subsequent pairwise workspace.
                    all_projection = build_final_query_projections(query, structure)
                    for begin in range(0, len(query), chunk):
                        q = query[begin:begin + chunk]
                        s = scores[begin:begin + chunk]
                        y = labels[begin:begin + chunk]
                        projection = FinalQueryProjections(
                            all_projection.comparative[begin:begin + chunk],
                            all_projection.class_name[begin:begin + chunk])
                        baseline = ids[s.argmax(1)]
                        right["anchor"] += torch.bincount(y, weights=(baseline == y).double(), minlength=bundle.nb)
                        for variant in variants:
                            result = apply_final_tiebreak(s, q, ids, structure, session["isb"],
                                                        configs[condition][variant], query_projections=projection)
                            assert bool(torch.isfinite(result.correction).all())
                            assert float(result.correction.abs().max()) <= 1.00002
                            assert result.max_abs_base_correction_range <= 2e-5
                            if session["t"] == 0:
                                assert torch.equal(result.prediction_classes, baseline)
                            right[variant] += torch.bincount(y, weights=(result.prediction_classes == y).double(), minlength=bundle.nb)
                    for variant in variants + ["anchor"]:
                        accuracy = 100 * right[variant][ids] / counts[ids]
                        base_acc = float(accuracy[session["isb"]].mean())
                        novel_acc = float(accuracy[~session["isb"]].mean()) if bool((~session["isb"]).any()) else None
                        row = {"avg": float(accuracy.mean()), "base": base_acc, "novel": novel_acc,
                               "harm": 2 * base_acc * novel_acc / max(base_acc + novel_acc, 1e-12) if novel_acc is not None else None}
                        (anchor_values if variant == "anchor" else values[variant]).append(row)
                    del projection, all_projection, structure, scores, query
                rec = output["conditions"].setdefault(condition, {"episodes": [], "per_episode": {v: [] for v in variants}, "anchor": []})
                rec["episodes"].append(episode)
                for variant in variants + ["anchor"]:
                    rows = anchor_values if variant == "anchor" else values[variant]
                    metrics = {"avg": sum(r["avg"] for r in rows) / len(rows),
                               "base_final": rows[-1]["base"], "novel_final": rows[-1]["novel"],
                               "harm_avg": sum(r["harm"] for r in rows[1:]) / (len(rows) - 1)}
                    (rec["anchor"] if variant == "anchor" else rec["per_episode"][variant]).append(metrics)
                save()
                print("episode=%d %s %s %s delta=%+.6f elapsed=%.1fs" %
                      (episode, args.dataset, args.anchor, condition,
                       rec["per_episode"][variants[1]][-1]["avg"] - rec["per_episode"][variants[0]][-1]["avg"],
                       time.time() - started), flush=True)
            for c, rows in supports.items():
                bundle.train_f[rows] = originals[c]
        output["complete"] = True
        output["wall_seconds"] = time.time() - started
        save()


if __name__ == "__main__":
    main()
