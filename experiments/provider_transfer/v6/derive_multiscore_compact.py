"""Derive compact TIEBREAK's ``(K, eta)`` independently for one anchor.

Every candidate uses all base-only pseudo-FSCIL sessions and the exact
shortlist-only deployment rule.  Target query/support tensors are deleted
before pseudo-episode construction.  This script never selects an anchor or
changes an anchor parameter; it selects only TIEBREAK's two public quantities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

import derive as episodes
from variant_bridge import (
    CANONICAL,
    apply_variant,
    build_structure,
    make_config,
    validate_variant,
)
from core import Bundle
from backbone_bundle import BackboneBundle
from hycal import PseudoEpisodeBank
from fdr_anchor import FDRScorer
from derive_compact_exact import (
    ACCURACY_TOLERANCE,
    K_GRID,
    conditional_nll_diagnostic,
    select_exact_accuracy_strength,
    select_accuracy_strength,
)
from multiscore_anchors import (
    ALL_ANCHORS,
    DISPLAY_NAMES,
    episode_anchor_config,
    pseudo_anchor_scores,
    pseudo_episode_lda_metric,
)
from final_tiebreak import METHOD_REVISION, VARIANTS as FINAL_VARIANTS


def _empty_chunks() -> dict:
    return {
        K: {
            "standardized": [],
            "correction": [],
            "shortlist": [],
            "target_columns": [],
            "labels": [],
            "groups": [],
            "active": [],
        }
        for K in K_GRID
    }


def _append_padded(record: dict, output, target, labels, group, width: int) -> None:
    actual = int(output.shortlist.shape[1])
    pad = int(width) - actual
    if pad:
        standardized = torch.cat(
            [
                output.standardized_anchor,
                torch.full(
                    (labels.shape[0], pad),
                    float("-inf"),
                    device=labels.device,
                    dtype=output.standardized_anchor.dtype,
                ),
            ],
            1,
        )
        correction = torch.cat(
            [
                output.correction,
                torch.zeros(
                    labels.shape[0],
                    pad,
                    device=labels.device,
                    dtype=output.correction.dtype,
                ),
            ],
            1,
        )
        shortlist = torch.cat(
            [
                output.shortlist,
                torch.full(
                    (labels.shape[0], pad),
                    -1,
                    device=labels.device,
                    dtype=output.shortlist.dtype,
                ),
            ],
            1,
        )
        active = torch.cat(
            [
                torch.ones(
                    labels.shape[0], actual, device=labels.device, dtype=torch.bool
                ),
                torch.zeros(
                    labels.shape[0], pad, device=labels.device, dtype=torch.bool
                ),
            ],
            1,
        )
    else:
        standardized = output.standardized_anchor
        correction = output.correction
        shortlist = output.shortlist
        active = torch.ones_like(shortlist, dtype=torch.bool)
    record["standardized"].append(standardized)
    record["correction"].append(correction)
    record["shortlist"].append(shortlist)
    record["target_columns"].append(target)
    record["labels"].append(labels)
    record["groups"].append(group)
    record["active"].append(active)


@torch.no_grad()
def collect_all_k(
    dataset: str,
    anchor_name: str,
    episodes_count: int,
    shots: int,
    backbone_bundle: str | None = None,
    pair_cache: str | None = None,
    episode_salt: str = "canonical",
    episode_offset: int = 0,
    episode_indices: list[int] | None = None,
    fdr_asset: str | None = None,
    variant: str = "repaired",
) -> tuple[dict, dict]:
    bundle = (
        BackboneBundle(
            backbone_bundle,
            need_maps=False,
            fill_missing_pair=True,
            pair_cache=pair_cache,
        )
        if backbone_bundle
        else Bundle(
            dataset,
            need_maps=False,
            fill_missing_pair=True,
            pair_cache=pair_cache,
        )
    )
    if bundle.ds != dataset:
        raise RuntimeError("backbone-bundle dataset mismatch")
    target_rows_deleted = int(bundle.test_f.shape[0])
    del bundle.test_f
    del bundle.test_y

    anchor_config = episode_anchor_config(dataset, anchor_name)
    fdr_scorer = (
        FDRScorer(fdr_asset, dataset, bundle.train_f.device)
        if anchor_name == "fdr" and fdr_asset
        else None
    )
    if anchor_name == "fdr" and fdr_scorer is None:
        raise ValueError("FDR derivation requires --fdr-asset")
    chunks = _empty_chunks()
    sessions_per_episode: list[int] = []
    lda_diagnostics: list[dict] = []
    if episode_salt != "canonical":
        def salted_seed(ds: str, episode_index: int) -> int:
            digest = hashlib.sha256(
                (
                    "tiebreak_pseudo|%s|%s|%d"
                    % (episode_salt, ds, int(episode_index))
                ).encode()
            ).hexdigest()
            return int(digest[:8], 16)

        episodes._seed = salted_seed
    episodes._EPI_CACHE.clear()
    source_indices = (
        list(map(int, episode_indices))
        if episode_indices is not None
        else [int(episode_offset) + index for index in range(episodes_count)]
    )
    if len(source_indices) != episodes_count or len(set(source_indices)) != len(
        source_indices
    ):
        raise ValueError("episode indices must be unique and match episode count")
    for episode_index, source_episode_index in enumerate(source_indices):
        stream = episodes.build_episode(
            bundle, source_episode_index, anchor_config, shots=shots
        )
        sessions_per_episode.append(len(stream))
        hycal_bank = (
            PseudoEpisodeBank(bundle, stream, episode_index)
            if anchor_name == "hycal"
            else None
        )
        lda_metric = None
        if anchor_name == "shared_lda":
            lda_metric, diagnostics = pseudo_episode_lda_metric(stream[0])
            lda_diagnostics.append({"episode": episode_index, **diagnostics})
        for session in stream:
            ids = session["ids"]
            query = bundle.train_f[session["qrows"]]
            precomputed_fdr = (
                fdr_scorer.score(query, ids, session["V"], session["isb"])
                if fdr_scorer is not None
                else None
            )
            scores = pseudo_anchor_scores(
                anchor_name,
                bundle,
                query,
                session,
                lda_metric=lda_metric,
                hycal_scores=(hycal_bank.scores(bundle, session) if hycal_bank else None),
                fdr_scores=precomputed_fdr,
            )
            pair = bundle.H_all[ids][:, ids]
            structure = build_structure(
                variant,
                pair,
                session["lab"],
                text_names=bundle.text_names[ids],
                is_base=session["isb"],
            )
            target = (
                ids.unsqueeze(0) == session["qy"].unsqueeze(1)
            ).float().argmax(1).long()
            group = torch.full_like(
                target, episode_index * 1000 + int(session["t"])
            )
            for K in K_GRID:
                output = apply_variant(
                    structure,
                    scores,
                    query,
                    ids,
                    session["isb"],
                    make_config(variant, K, 0.0),
                )
                _append_padded(
                    chunks[K], output, target, session["qy"], group, width=K
                )

    packed = {
        K: {name: torch.cat(values) for name, values in record.items()}
        for K, record in chunks.items()
    }
    audit = {
        "target_rows_deleted_before_derivation": target_rows_deleted,
        "episodes": int(episodes_count),
        "sessions_per_episode": sessions_per_episode,
        "all_pseudo_sessions_included": bool(
            sessions_per_episode
            and all(count == sessions_per_episode[0] for count in sessions_per_episode)
        ),
        "rows_by_K": {
            str(K): int(record["labels"].numel()) for K, record in packed.items()
        },
        "shared_lda_metrics": lda_diagnostics,
        "episode_salt": episode_salt,
        "episode_offset": int(episode_offset),
        "source_episode_indices": source_indices,
        "fdr_asset": str(Path(fdr_asset).resolve()) if fdr_asset else None,
        "fdr_asset_sha256": fdr_scorer.asset_sha256 if fdr_scorer else None,
    }
    return packed, audit


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("anchor", choices=ALL_ANCHORS)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument(
        "--backbone-bundle",
        help=(
            "prospective representation-complete bundle; omission selects the "
            "canonical deployed ViT-B/16 artifacts"
        ),
    )
    parser.add_argument(
        "--pair-cache",
        help=(
            "frozen prompt-member subset cache matching either the canonical "
            "dataset assets or --backbone-bundle"
        ),
    )
    parser.add_argument("--episode-salt", default="canonical")
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument(
        "--episode-indices",
        help="comma-separated explicit pseudo-episode indices (for LOO controls)",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--fdr-asset",
        help="frozen matched FDR description/keyword asset (required for anchor=fdr)",
    )
    parser.add_argument(
        "--variant",
        default="repaired",
        help="TIEBREAK structure to derive for; canonical reproduces the submitted rule",
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.shots < 1:
        parser.error("episodes and shots must be positive")
    try:
        variant = validate_variant(args.variant)
    except ValueError as error:
        parser.error(str(error))
    if args.episode_offset < 0:
        parser.error("--episode-offset must be nonnegative")
    if args.anchor == "fdr" and not args.fdr_asset:
        parser.error("anchor=fdr requires --fdr-asset")
    if args.anchor != "fdr" and args.fdr_asset:
        parser.error("--fdr-asset is only valid for anchor=fdr")
    explicit_indices = None
    if args.episode_indices:
        try:
            explicit_indices = [
                int(value.strip())
                for value in args.episode_indices.split(",")
                if value.strip()
            ]
        except ValueError:
            parser.error("--episode-indices must contain integers")
        if (
            not explicit_indices
            or min(explicit_indices) < 0
            or len(explicit_indices) != len(set(explicit_indices))
        ):
            parser.error("--episode-indices must be unique nonnegative integers")
        if args.episode_offset != 0:
            parser.error("--episode-indices and --episode-offset are mutually exclusive")
        args.episodes = len(explicit_indices)

    started = time.time()
    records, isolation_audit = collect_all_k(
        args.dataset,
        args.anchor,
        args.episodes,
        args.shots,
        backbone_bundle=args.backbone_bundle,
        pair_cache=args.pair_cache,
        episode_salt=args.episode_salt,
        episode_offset=args.episode_offset,
        episode_indices=explicit_indices,
        fdr_asset=args.fdr_asset,
        variant=variant,
    )
    trace = []
    for K in K_GRID:
        record = records[K]
        accuracy = (
            select_exact_accuracy_strength(**record)
            if variant in FINAL_VARIANTS
            else select_accuracy_strength(**record)
        )
        coverage = float(
            (record["shortlist"] == record["target_columns"].unsqueeze(1))
            .any(1)
            .float()
            .mean()
        )
        nll = conditional_nll_diagnostic(
            record["standardized"],
            record["correction"],
            record["shortlist"],
            record["target_columns"],
            record["labels"],
            record["groups"],
            accuracy["factor_scale"],
            accuracy.get(
                "searched_normalized_max",
                max(3.0, 2.0 * float(accuracy["normalized_strength"])),
            ),
        )
        trace.append(
            {
                "K": int(K),
                "eta": float(accuracy["eta"]),
                "acc_selector": accuracy,
                "conditional_nll_diagnostic": nll,
                "shortlist_truth_coverage": coverage,
                "rows": int(record["labels"].numel()),
                "pseudo_sessions": int(torch.unique(record["groups"]).numel()),
            }
        )
        print(
            "dataset=%s anchor=%s K=%d eta=%.9f acc=%.9f delta=%+.9f coverage=%.9f"
            % (
                args.dataset,
                args.anchor,
                K,
                accuracy["eta"],
                accuracy["accuracy"],
                accuracy["accuracy_improvement"],
                coverage,
            ),
            flush=True,
        )

    best = trace[0]
    for row in trace[1:]:
        gain = row["acc_selector"]["accuracy"] - best["acc_selector"]["accuracy"]
        if gain > ACCURACY_TOLERANCE or (
            abs(gain) <= ACCURACY_TOLERANCE and row["K"] < best["K"]
        ):
            best = row
    payload = {
        "schema": "tiebreak_compact-multiscore-derivation-v1",
        "dataset": args.dataset,
        "variant": variant,
        "method_revision": METHOD_REVISION if variant in FINAL_VARIANTS else None,
        "anchor": args.anchor,
        "anchor_display_name": DISPLAY_NAMES[args.anchor],
        "anchor_parameters_selected": False,
        "representation": (
            "prospective representation-complete backbone bundle"
            if args.backbone_bundle
            else "canonical deployed OpenAI CLIP ViT-B/16"
        ),
        "backbone_bundle": (
            str(Path(args.backbone_bundle).resolve()) if args.backbone_bundle else None
        ),
        "pair_cache": (
            str(Path(args.pair_cache).resolve()) if args.pair_cache else None
        ),
        "fdr_asset": (
            str(Path(args.fdr_asset).resolve()) if args.fdr_asset else None
        ),
        "fdr_asset_sha256": isolation_audit.get("fdr_asset_sha256"),
        "episode_salt": args.episode_salt,
        "episode_offset": int(args.episode_offset),
        "episode_indices": explicit_indices,
        "public_config": {"K": int(best["K"]), "eta": float(best["eta"])},
        "fixed_method": (
            "immutable final_tiebreak revision %r; public operating "
            "configuration contains only K and eta" % METHOD_REVISION
            if variant in FINAL_VARIANTS
            else (
                "immutable design_tiebreak structural key %r; public operating "
                "configuration contains only K and eta" % variant
            )
        ),
        "information_boundary": (
            "labelled base rows and base-only pseudo-FSCIL episodes only; "
            "target tensors deleted before episode construction"
        ),
        "decision_rule": "argmax over the corrected top-K anchor shortlist only",
        "selection": (
            "class-balanced pseudo-session accuracy; equal pseudo-session mass; "
            + (
                "exact deployment-stable affine interval sweep; "
                if variant in FINAL_VARIANTS
                else "adaptive normalized-strength grid; "
            )
            + "ties within 1e-6 prefer smaller K then smaller eta"
        ),
        "candidate_K": list(K_GRID),
        "episodes": int(args.episodes),
        "shots": int(args.shots),
        "isolation_audit": isolation_audit,
        "best": best,
        "trace": trace,
        "runtime_seconds": time.time() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(output)
    print("wrote %s" % output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
