"""Evaluate compact TIEBREAK on exact frozen-feature FSCIL scorers.

Each anchor is left unchanged and receives its own base-only-derived ``K`` and
``eta``.  All anchor/TIEBREAK pairs share seeds, supports, queries, class order,
feature tensors, and pair-prompt tensors.  No trained comparator is run here.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from backbone_bundle import BackboneBundle
from variant_bridge import (
    CANONICAL,
    apply_variant,
    build_structure,
    make_config,
    validate_variant,
)
from core import DEV, ROOT, SPECS, Bundle, frozen
from hycal import TargetBaseBank, method_config as hycal_method_config
from fdr_anchor import FDRScorer
from multiscore_anchors import (
    ANCHORS,
    ALL_ANCHORS,
    DISPLAY_NAMES,
    target_anchor_scores,
    target_shared_lda_metric,
    target_unit_prototypes,
)
from ula_anchor import (
    ULA_ADJUSTMENT_SCALE,
    ULA_BASE_ENTROPY_TEMPERATURE,
    ULA_ENTROPY_SLOPE,
    ULA_ENTROPY_THRESHOLD,
    ULA_LOGIT_TEMPERATURE,
    ULA_MARGIN_THRESHOLD,
    ULA_README_LOGIT_TEMPERATURE,
    ULA_SOURCE_COMMIT,
    ULA_SOURCE_REPOSITORY,
)
from run_exact_bimc_eval import arm_payload, cfg_float, precise_metric, summarize_precise
from final_tiebreak import (
    BOUNDARY_PRESERVING_VARIANTS,
    METHOD_REVISION,
    VARIANTS as FINAL_VARIANTS,
    build_final_query_projections,
)


def parse_seeds(text: str) -> list[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(value) for value in part.split("-", 1))
            values.extend(range(lo, hi + 1))
        else:
            values.append(int(part))
    if not values or len(values) != len(set(values)):
        raise ValueError("seeds must be a non-empty set of unique integers")
    return values


def parse_anchor_names(text: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    if not values or len(values) != len(set(values)):
        raise ValueError("anchors must be a non-empty set of unique names")
    unknown = [name for name in values if name not in ALL_ANCHORS]
    if unknown:
        raise ValueError("unknown anchors %s; expected members of %s" % (unknown, ALL_ANCHORS))
    return values


def anchor_key(name: str) -> str:
    return "anchor_" + name


def tiebreak_key(name: str) -> str:
    return "tiebreak_" + name


def load_operating(
    directory: Path,
    dataset: str,
    expected_backbone_bundle: str | None = None,
    expected_pair_cache: str | None = None,
    anchor_names: tuple[str, ...] = ANCHORS,
    variant: str = "repaired",
) -> tuple[dict, dict, int]:
    operating = {}
    artifacts = {}
    operating_shots = set()
    for name in anchor_names:
        path = directory / ("%s_%s.json" % (dataset, name))
        payload = json.loads(path.read_text())
        if payload.get("schema") not in {
            "tiebreak_compact-multiscore-derivation-v1",
            "tiebreak_compact-multiscore-diagnostic-operating-v1",
        }:
            raise RuntimeError("unexpected derivation schema in %s" % path)
        if (
            payload.get("schema")
            == "tiebreak_compact-multiscore-diagnostic-operating-v1"
            and payload.get("diagnostic_only") is not True
        ):
            raise RuntimeError("diagnostic operating artifact lacks scope gate: %s" % path)
        if payload.get("dataset") != dataset or payload.get("anchor") != name:
            raise RuntimeError("derivation identity mismatch in %s" % path)
        public = payload.get("public_config", {})
        if set(public) != {"K", "eta"}:
            raise RuntimeError("%s must expose exactly K and eta" % path)
        if payload.get("anchor_parameters_selected") is not False:
            raise RuntimeError("anchor parameters were selected in %s" % path)
        if payload.get("decision_rule") != (
            "argmax over the corrected top-K anchor shortlist only"
        ):
            raise RuntimeError("decision-rule mismatch in %s" % path)
        recorded_bundle = payload.get("backbone_bundle")
        if expected_backbone_bundle is None:
            if recorded_bundle is not None:
                raise RuntimeError("prospective derivation used for canonical run: %s" % path)
        elif recorded_bundle is None or Path(recorded_bundle).resolve() != Path(
            expected_backbone_bundle
        ).resolve():
            raise RuntimeError("backbone derivation/bundle mismatch in %s" % path)
        recorded_pair = payload.get("pair_cache")
        if expected_pair_cache is None:
            if recorded_pair is not None:
                raise RuntimeError("prompt-subset derivation used for full-bank run: %s" % path)
        elif recorded_pair is None or Path(recorded_pair).resolve() != Path(
            expected_pair_cache
        ).resolve():
            raise RuntimeError("prompt-member derivation/cache mismatch in %s" % path)
        audit = payload.get("isolation_audit", {})
        if not audit.get("all_pseudo_sessions_included"):
            raise RuntimeError("pseudo-session omission in %s" % path)
        if len(set(audit.get("rows_by_K", {}).values())) != 1:
            raise RuntimeError("K candidates saw different rows in %s" % path)
        recorded_variant = payload.get("variant", CANONICAL)
        if recorded_variant != variant:
            raise RuntimeError(
                "derivation variant %r does not match requested %r in %s"
                % (recorded_variant, variant, path)
            )
        if (
            variant in FINAL_VARIANTS
            and payload.get("method_revision") != METHOD_REVISION
        ):
            raise RuntimeError(
                "final-method revision mismatch in %s: expected %r, found %r"
                % (path, METHOD_REVISION, payload.get("method_revision"))
            )
        operating[name] = make_config(
            variant, int(public["K"]), float(public["eta"])
        )
        artifacts[name] = str(path)
        operating_shots.add(int(payload["shots"]))
    if len(operating_shots) != 1:
        raise RuntimeError(
            "all scorer-specific operating artifacts must use one shot count"
        )
    return operating, artifacts, operating_shots.pop()


def validate_support_manifest(
    directory: Path,
    dataset: str,
    shots: int,
    seed: int,
    bundle,
    support_state: dict,
) -> str:
    """Require exact agreement with a pre-verified support-index manifest."""

    path = directory / ("support_%s_k%d_seed%d.json" % (dataset, shots, seed))
    payload = json.loads(path.read_text())
    if (
        payload.get("dataset") != dataset
        or int(payload.get("shots", -1)) != int(shots)
        or int(payload.get("seed", -1)) != int(seed)
    ):
        raise RuntimeError("support-manifest identity mismatch in %s" % path)
    if float(payload.get("reconstruction_error", float("inf"))) > 1e-5:
        raise RuntimeError("support manifest was not reconstruction-verified: %s" % path)
    expected_tasks = {
        int(task): list(map(int, classes))
        for task, classes in payload["task_novel_classes"].items()
    }
    actual_tasks = {
        int(task): list(map(int, classes))
        for task, classes in support_state["task_novel_classes"].items()
    }
    if expected_tasks != actual_tasks:
        raise RuntimeError("support-manifest class schedule mismatch in %s" % path)
    expected_classes = set(map(int, payload["support_by_class"]))
    if expected_classes != set(map(int, support_state["support_by_class"])):
        raise RuntimeError("support-manifest class-set mismatch in %s" % path)
    for class_id, rows in payload["support_by_class"].items():
        class_id = int(class_id)
        expected = bundle.train_f[torch.as_tensor(rows, device=DEV).long()]
        actual = support_state["support_by_class"][class_id]
        if expected.shape != actual.shape or not torch.equal(expected, actual):
            delta = (
                float((expected - actual).abs().max().item())
                if expected.shape == actual.shape and expected.numel()
                else float("inf")
            )
            raise RuntimeError(
                "support-manifest tensor mismatch in %s class=%d max_abs=%.9g"
                % (path, class_id, delta)
            )
    return str(path)


def apply_declared_support_corruption(
    support_state: dict,
    mode: str,
    feats_by_class: dict,
    num_base: int,
) -> dict:
    """Apply one deterministic stress test after exact clean-map validation."""

    allowed = {"clean", "drop_one", "duplicate_one", "cross_class_one", "base_mismatch_one", "antipodal_outlier_one"}
    if mode not in allowed:
        raise ValueError("unknown support corruption %r" % mode)
    output = {
        "task_novel_classes": {
            int(task): list(map(int, classes))
            for task, classes in support_state["task_novel_classes"].items()
        },
        "support_by_class": {
            int(class_id): features.clone()
            for class_id, features in support_state["support_by_class"].items()
        },
    }
    if mode == "clean":
        return output
    original = {
        class_id: features.clone()
        for class_id, features in output["support_by_class"].items()
    }
    for task, classes in sorted(output["task_novel_classes"].items()):
        for position, class_id in enumerate(classes):
            block = original[class_id]
            if block.shape[0] < 2:
                raise RuntimeError("support corruption requires at least two shots")
            if mode == "drop_one":
                changed = block[:-1]
            else:
                changed = block.clone()
                if mode == "duplicate_one":
                    changed[-1] = block[0]
                elif mode == "cross_class_one":
                    donor = classes[(position + 1) % len(classes)]
                    changed[-1] = original[int(donor)][0]
                elif mode == "base_mismatch_one":
                    donor = (int(class_id) + int(task)) % int(num_base)
                    changed[-1] = feats_by_class[donor][0]
                elif mode == "antipodal_outlier_one":
                    changed[-1] = torch.nn.functional.normalize(
                        -block[:-1].mean(0), dim=0
                    )
            output["support_by_class"][int(class_id)] = changed
    return output


def load_novel_order(path: str | Path, dataset: str, num_base: int, num_classes: int) -> dict:
    record = json.loads(Path(path).read_text())
    if (
        record.get("schema") != "tiebreak_novel-order-v1"
        or record.get("dataset") != dataset
    ):
        raise RuntimeError("invalid novel-order manifest %s" % path)
    order = list(map(int, record["novel_order_original_class_ids"]))
    expected = set(range(int(num_base), int(num_classes)))
    if len(order) != len(expected) or set(order) != expected:
        raise RuntimeError("novel order is not a permutation of target novel classes")
    new_to_old = list(range(int(num_base))) + order
    old_to_new = [0] * int(num_classes)
    for new, old in enumerate(new_to_old):
        old_to_new[old] = new
    return {**record, "new_to_old": new_to_old, "old_to_new": old_to_new}


def apply_novel_order(bundle, cache: dict, pair: torch.Tensor, order: dict):
    """Relabel all representation-dependent tensors into canonical session slots."""

    new_to_old = torch.tensor(order["new_to_old"], device=DEV).long()
    old_to_new = torch.tensor(order["old_to_new"], device=DEV).long()
    bundle.tr_y = old_to_new[bundle.tr_y]
    bundle.test_y = old_to_new[bundle.test_y]
    bundle.H_all = bundle.H_all[new_to_old][:, new_to_old]
    bundle.text_names = bundle.text_names[new_to_old]
    bundle.description_proto = bundle.description_proto[new_to_old]
    bundle.t_resultant = bundle.t_resultant[new_to_old]
    bundle.t_inherited = bundle.t_inherited[new_to_old]
    bundle.dblocks = [bundle.dblocks[int(old)] for old in new_to_old.tolist()]

    reordered = dict(cache)
    cpu_new_to_old = new_to_old.cpu()
    cpu_old_to_new = old_to_new.cpu()
    for key in ("text_features", "description_proto", "desc_resultant"):
        if key in reordered:
            reordered[key] = reordered[key][cpu_new_to_old]
    if "description_targets" in reordered:
        reordered["description_targets"] = cpu_old_to_new[
            reordered["description_targets"].long()
        ]
    pair = pair[new_to_old][:, new_to_old]
    return reordered, pair


def ordered_support_state(
    directory: Path,
    dataset: str,
    shots: int,
    seed: int,
    bundle,
    order: dict,
    class_index_in_task,
) -> tuple[dict, str]:
    """Map each verified original-class support to its frozen arrival slot."""

    path = directory / ("support_%s_k%d_seed%d.json" % (dataset, shots, seed))
    payload = json.loads(path.read_text())
    if (
        payload.get("dataset") != dataset
        or int(payload.get("shots", -1)) != int(shots)
        or int(payload.get("seed", -1)) != int(seed)
        or float(payload.get("reconstruction_error", float("inf"))) > 1e-5
    ):
        raise RuntimeError("invalid source support map for order: %s" % path)
    support = {}
    for new_id in range(bundle.nb, bundle.ncls):
        old_id = int(order["new_to_old"][new_id])
        rows = payload["support_by_class"].get(str(old_id))
        if rows is None:
            raise RuntimeError("ordered class lacks verified support rows")
        features = bundle.train_f[torch.as_tensor(rows, device=DEV).long()]
        if features.shape[0] != int(shots):
            raise RuntimeError("ordered support shot mismatch")
        support[new_id] = features
    tasks = {
        task: list(map(int, class_index_in_task[task]))
        for task in range(1, len(class_index_in_task))
    }
    return {"task_novel_classes": tasks, "support_by_class": support}, str(path)


def _empty_behavior() -> dict:
    return {
        "queries": 0,
        "changed": 0,
        "rescued": 0,
        "harmed": 0,
        "right_unchanged": 0,
        "wrong_unchanged": 0,
        "truth_in_shortlist": 0,
        "truth_outside_shortlist": 0,
        "absolute_correction_sum": 0.0,
        "absolute_correction_max": 0.0,
        "sessions": [],
    }


def _behavior_row(
    task: int,
    labels: torch.Tensor,
    anchor_prediction: torch.Tensor,
    output,
    correction_scale: float,
    num_base: int,
    scores: torch.Tensor | None = None,
) -> dict:
    prediction = output.prediction_classes
    changed = prediction != anchor_prediction
    anchor_ok = anchor_prediction == labels
    method_ok = prediction == labels
    truth_columns = labels
    covered = (output.shortlist == truth_columns.unsqueeze(1)).any(1)
    absolute = (float(correction_scale) * output.correction).abs()
    row = {
        "task": int(task),
        "queries": int(labels.numel()),
        "changed": int(changed.sum()),
        "rescued": int((changed & ~anchor_ok & method_ok).sum()),
        "harmed": int((changed & anchor_ok & ~method_ok).sum()),
        "right_unchanged": int((~changed & anchor_ok).sum()),
        "wrong_unchanged": int((~changed & ~anchor_ok).sum()),
        "truth_in_shortlist": int(covered.sum()),
        "truth_outside_shortlist": int((~covered).sum()),
        "absolute_correction_sum": float(absolute.sum().item()),
        "absolute_correction_max": float(absolute.max().item()),
        "base": {},
        "novel": {},
    }
    for role, mask in (("base", labels < int(num_base)), ("novel", labels >= int(num_base))):
        row[role] = {
            "queries": int(mask.sum()),
            "changed": int((changed & mask).sum()),
            "rescued": int((changed & ~anchor_ok & method_ok & mask).sum()),
            "harmed": int((changed & anchor_ok & ~method_ok & mask).sum()),
            "truth_in_shortlist": int((covered & mask).sum()),
        }
    if scores is not None:
        row["rich_profile"] = _rich_profile(
            labels,
            scores,
            anchor_prediction,
            output,
            float(correction_scale),
            int(num_base),
        )
    return row


def _event_counts(
    mask: torch.Tensor,
    changed: torch.Tensor,
    anchor_ok: torch.Tensor,
    method_ok: torch.Tensor,
    covered: torch.Tensor,
) -> dict:
    return {
        "queries": int(mask.sum()),
        "anchor_correct": int((mask & anchor_ok).sum()),
        "method_correct": int((mask & method_ok).sum()),
        "changed": int((mask & changed).sum()),
        "rescued": int((mask & changed & ~anchor_ok & method_ok).sum()),
        "harmed": int((mask & changed & anchor_ok & ~method_ok).sum()),
        "truth_in_shortlist": int((mask & covered).sum()),
        "truth_outside_shortlist": int((mask & ~covered).sum()),
    }


_EVENT_KEYS = (
    "queries",
    "anchor_correct",
    "method_correct",
    "changed",
    "rescued",
    "harmed",
    "truth_in_shortlist",
    "truth_outside_shortlist",
)


def _event_matrix(
    changed: torch.Tensor,
    anchor_ok: torch.Tensor,
    method_ok: torch.Tensor,
    covered: torch.Tensor,
) -> torch.Tensor:
    """Encode all audit events once so grouped counts need one reduction."""

    return torch.stack(
        (
            torch.ones_like(changed, dtype=torch.bool),
            anchor_ok,
            method_ok,
            changed,
            changed & ~anchor_ok & method_ok,
            changed & anchor_ok & ~method_ok,
            covered,
            ~covered,
        ),
        dim=1,
    ).to(torch.int64)


def _event_dict(values: list[int]) -> dict:
    if len(values) != len(_EVENT_KEYS):
        raise ValueError("event-count row has the wrong width")
    return {key: int(value) for key, value in zip(_EVENT_KEYS, values)}


def _grouped_event_counts(
    group_index: torch.Tensor,
    group_count: int,
    events: torch.Tensor,
) -> list[dict]:
    """Count all events for all groups with one device-to-host transfer."""

    if group_index.ndim != 1 or events.shape != (
        group_index.numel(),
        len(_EVENT_KEYS),
    ):
        raise ValueError("group indices and event rows are not aligned")
    if isinstance(group_count, bool) or int(group_count) != group_count or group_count < 0:
        raise ValueError("group_count must be a nonnegative integer")
    grouped = torch.zeros(
        int(group_count),
        len(_EVENT_KEYS),
        dtype=torch.int64,
        device=events.device,
    )
    if group_index.numel():
        if bool((group_index < 0).any()) or bool((group_index >= group_count).any()):
            raise ValueError("group index is outside the declared range")
        grouped.index_add_(0, group_index.long(), events)
    return [_event_dict(row) for row in grouped.detach().cpu().tolist()]


def _equal_mass_bins(values: torch.Tensor, count: int = 10) -> torch.Tensor:
    order = torch.argsort(values, stable=True)
    bins = torch.empty_like(order)
    bins[order] = torch.arange(values.numel(), device=values.device) * int(count) // max(
        values.numel(), 1
    )
    return bins.clamp_max(int(count) - 1)


def _rich_profile(
    labels: torch.Tensor,
    scores: torch.Tensor,
    anchor_prediction: torch.Tensor,
    output,
    correction_scale: float,
    num_base: int,
) -> dict:
    """Compact failure strata; no target statistic feeds back into prediction."""

    prediction = output.prediction_classes
    changed = prediction != anchor_prediction
    anchor_ok = anchor_prediction == labels
    method_ok = prediction == labels
    covered = (output.shortlist == labels.unsqueeze(1)).any(1)
    true_scores = scores.gather(1, labels.unsqueeze(1)).squeeze(1)
    truth_rank = 1 + (scores > true_scores.unsqueeze(1)).sum(1)
    top2 = scores.topk(min(2, scores.shape[1]), dim=1).values
    margin = (
        top2[:, 0] - top2[:, 1]
        if top2.shape[1] == 2
        else torch.full_like(top2[:, 0], float("inf"))
    )
    magnitude = (
        (float(correction_scale) * output.correction).abs().max(1).values
        if output.correction.shape[1]
        else torch.zeros_like(margin)
    )
    margin_bins = _equal_mass_bins(margin)
    magnitude_bins = _equal_mass_bins(magnitude)
    events = _event_matrix(changed, anchor_ok, method_ok, covered)

    def grouped(index: torch.Tensor, labels_: list[str]) -> dict:
        rows = _grouped_event_counts(index, len(labels_), events)
        return {label: row for label, row in zip(labels_, rows)}

    rank_index = torch.full_like(truth_rank, 5)
    rank_index[truth_rank == 1] = 0
    rank_index[truth_rank == 2] = 1
    rank_index[(truth_rank >= 3) & (truth_rank <= 5)] = 2
    rank_index[(truth_rank >= 6) & (truth_rank <= 10)] = 3
    rank_index[(truth_rank >= 11) & (truth_rank <= 20)] = 4

    unique_classes, class_inverse = torch.unique(
        labels, sorted=True, return_inverse=True
    )
    class_ids = unique_classes.detach().cpu().tolist()
    class_counts = _grouped_event_counts(
        class_inverse, len(class_ids), events
    )
    class_rows = {
        str(int(class_id)): row
        for class_id, row in zip(class_ids, class_counts)
    }

    transition_rows = {}
    changed_indices = changed.nonzero(as_tuple=True)[0]
    if changed_indices.numel():
        width = int(scores.shape[1])
        keys = (
            anchor_prediction[changed_indices] * width + prediction[changed_indices]
        )
        unique, inverse, counts = torch.unique(
            keys, sorted=True, return_inverse=True, return_counts=True
        )
        transition_counts = _grouped_event_counts(
            inverse, unique.numel(), events[changed_indices]
        )
        for key, count, event_row in zip(
            unique.detach().cpu().tolist(),
            counts.detach().cpu().tolist(),
            transition_counts,
        ):
            source, target = divmod(int(key), width)
            transition_rows["%d>%d" % (source, target)] = {
                **event_row,
                "count": int(count),
            }

    summary_counts = _event_dict(events.sum(0).detach().cpu().tolist())
    summary_scalars = torch.stack(
        (
            margin.mean(),
            margin.max(),
            magnitude.mean(),
            magnitude.max(),
            (labels < int(num_base)).sum().to(margin.dtype),
            (labels >= int(num_base)).sum().to(margin.dtype),
        )
    ).detach().cpu().tolist()

    return {
        "class": class_rows,
        "truth_rank": grouped(
            rank_index, ["1", "2", "3-5", "6-10", "11-20", ">20"]
        ),
        "anchor_margin_decile": grouped(
            margin_bins, [str(index) for index in range(10)]
        ),
        "correction_magnitude_decile": grouped(
            magnitude_bins, [str(index) for index in range(10)]
        ),
        "transition": transition_rows,
        "summary": {
            **summary_counts,
            "mean_anchor_margin": float(summary_scalars[0]),
            "max_anchor_margin": float(summary_scalars[1]),
            "mean_max_absolute_correction": float(summary_scalars[2]),
            "max_absolute_correction": float(summary_scalars[3]),
            "base_queries": int(summary_scalars[4]),
            "novel_queries": int(summary_scalars[5]),
        },
    }


def _merge_behavior(total: dict, row: dict) -> None:
    for key in (
        "queries", "changed", "rescued", "harmed", "right_unchanged",
        "wrong_unchanged", "truth_in_shortlist", "truth_outside_shortlist",
        "absolute_correction_sum",
    ):
        total[key] += row[key]
    total["absolute_correction_max"] = max(
        total["absolute_correction_max"], row["absolute_correction_max"]
    )
    total["sessions"].append(row)


def _finalize_behavior(record: dict) -> dict:
    queries = max(int(record["queries"]), 1)
    return {
        **record,
        "changed_fraction": record["changed"] / queries,
        "net_repairs": record["rescued"] - record["harmed"],
        "shortlist_truth_coverage": record["truth_in_shortlist"] / queries,
        "mean_absolute_correction": record["absolute_correction_sum"] / queries,
    }


def load_calibration_temperatures(
    directory: Path, dataset: str, variant: str
) -> tuple[dict, str]:
    path = directory / (dataset + ".json")
    payload = json.loads(path.read_text())
    if (
        payload.get("schema") != "tiebreak_base-only-temperature-v1"
        or payload.get("dataset") != dataset
        or payload.get("variant") != variant
        or payload.get("information_boundary")
        != "labelled base rows and base-only pseudo-FSCIL episodes only"
    ):
        raise RuntimeError("invalid base-only calibration artifact %s" % path)
    temperatures = {}
    for name in ANCHORS:
        record = payload.get("scorers", {}).get(name, {})
        if set(record.get("temperatures", {})) != {"anchor", "tiebreak"}:
            raise RuntimeError("missing scorer temperatures in %s" % path)
        temperatures[name] = {
            key: float(value) for key, value in record["temperatures"].items()
        }
        if min(temperatures[name].values()) <= 0:
            raise RuntimeError("temperature must be positive")
    return temperatures, str(path.resolve())


def _calibration_observation(
    logits: torch.Tensor,
    shortlist: torch.Tensor,
    labels: torch.Tensor,
    prediction: torch.Tensor,
    num_base: int,
    task: int,
) -> dict:
    probabilities = torch.softmax(logits.float(), dim=1)
    confidence = probabilities.max(1).values
    correct = prediction == labels
    match = shortlist == labels.unsqueeze(1)
    covered = match.any(1)
    target_position = match.float().argmax(1).long()
    true_probability = probabilities.gather(1, target_position.unsqueeze(1)).squeeze(1)
    squared_sum = (probabilities * probabilities).sum(1)
    multiclass_brier = squared_sum - 2.0 * true_probability + 1.0
    return {
        "confidence": confidence.cpu(),
        "correct": correct.cpu(),
        "covered": covered.cpu(),
        "true_probability": true_probability.cpu(),
        "multiclass_brier": multiclass_brier.cpu(),
        "entropy": (-(probabilities * probabilities.clamp_min(1e-12).log()).sum(1)).cpu(),
        "is_base": (labels < int(num_base)).cpu(),
        "task": torch.full_like(labels.cpu(), int(task)),
    }


def _calibration_summary(observations: list[dict]) -> dict:
    packed = {
        key: torch.cat([record[key] for record in observations])
        for key in observations[0]
    }

    def metrics(mask: torch.Tensor) -> dict:
        confidence = packed["confidence"][mask].float()
        correct = packed["correct"][mask].float()
        covered = packed["covered"][mask]
        true_probability = packed["true_probability"][mask].float()
        multiclass_brier = packed["multiclass_brier"][mask].float()
        entropy = packed["entropy"][mask].float()
        count = int(mask.sum())
        if count == 0:
            return {"queries": 0}
        fixed_bins = []
        ece = 0.0
        mce = 0.0
        edges = torch.linspace(0.0, 1.0, 16)
        for index in range(15):
            member = (
                (confidence >= edges[index]) & (confidence <= edges[index + 1])
                if index == 0
                else (confidence > edges[index]) & (confidence <= edges[index + 1])
            )
            size = int(member.sum())
            if size:
                accuracy = float(correct[member].mean())
                mean_confidence = float(confidence[member].mean())
                gap = abs(accuracy - mean_confidence)
                ece += size / count * gap
                mce = max(mce, gap)
            else:
                accuracy = None
                mean_confidence = None
            fixed_bins.append(
                {
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": size,
                    "accuracy": accuracy,
                    "confidence": mean_confidence,
                }
            )
        order = confidence.argsort()
        adaptive_ece = 0.0
        adaptive_bins = []
        for index in range(15):
            positions = order[index * count // 15 : (index + 1) * count // 15]
            if not positions.numel():
                continue
            accuracy = float(correct[positions].mean())
            mean_confidence = float(confidence[positions].mean())
            adaptive_ece += positions.numel() / count * abs(
                accuracy - mean_confidence
            )
            adaptive_bins.append(
                {
                    "count": int(positions.numel()),
                    "accuracy": accuracy,
                    "confidence": mean_confidence,
                }
            )
        selective = []
        descending = confidence.argsort(descending=True)
        for fraction in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
            size = max(1, int(round(fraction * count)))
            selected = descending[:size]
            selective.append(
                {
                    "coverage": size / count,
                    "risk": 1.0 - float(correct[selected].mean()),
                    "threshold": float(confidence[selected].min()),
                }
            )
        covered_count = int(covered.sum())
        return {
            "queries": count,
            "accuracy": float(correct.mean()),
            "mean_confidence": float(confidence.mean()),
            "accuracy_confidence_gap": float(correct.mean() - confidence.mean()),
            "ece_15": ece,
            "adaptive_ece_15": adaptive_ece,
            "mce_15": mce,
            "correctness_brier": float(((confidence - correct) ** 2).mean()),
            "mean_entropy": float(entropy.mean()),
            "shortlist_truth_coverage": covered_count / count,
            "conditional_nll": (
                float(-true_probability[covered].clamp_min(1e-12).log().mean())
                if covered_count
                else None
            ),
            "conditional_multiclass_brier": (
                float(multiclass_brier[covered].mean()) if covered_count else None
            ),
            "fixed_width_bins": fixed_bins,
            "adaptive_bins": adaptive_bins,
            "selective_risk": selective,
        }

    all_mask = torch.ones_like(packed["correct"], dtype=torch.bool)
    output = {
        "all": metrics(all_mask),
        "base": metrics(packed["is_base"]),
        "novel": metrics(~packed["is_base"]),
        "sessions": {},
    }
    for task in torch.unique(packed["task"], sorted=True).tolist():
        output["sessions"][str(int(task))] = metrics(packed["task"] == int(task))
    return output


from extra_anchors import EXTRA_ANCHORS, EXTRA_CONFIG  # further training-free scorers


def _config_for_anchor(
    name: str,
    cache: dict,
    cfg,
    lda_diagnostics: dict,
    representation: str = "OpenAI CLIP ViT-B/16",
) -> dict:
    common = {
        "display_name": DISPLAY_NAMES[name],
        "training_free": True,
        "target_query_adaptation": False,
        "frozen_representation": representation,
    }
    if name in EXTRA_ANCHORS:
        return {**common, **EXTRA_CONFIG[name]}
    if name == "hycal":
        return {
            **hycal_method_config(),
            "frozen_representation": representation,
        }
    if name == "fdr":
        return {
            **common,
            "implementation": (
                "matched FDR reconstruction; configuration supplied by a "
                "hash-frozen class-description/keyword asset"
            ),
            "reconstruction_status": "matched_not_source_parity",
        }
    if name == "clip_zeroshot":
        return {**common, "implementation": "cosine to frozen class-name text embeddings"}
    if name == "cosine_ncm":
        return {**common, "implementation": "cosine nearest class mean"}
    if name in {"ula_ncm", "ula_ncm_readme"}:
        return {
            **common,
            "implementation": (
                "released ULA Algorithm 1 transferred to temperature-scaled "
                "cosine NCM; not an official SAVC reproduction"
            ),
            "source_repository": ULA_SOURCE_REPOSITORY,
            "source_commit": ULA_SOURCE_COMMIT,
            "logit_temperature": (
                ULA_LOGIT_TEMPERATURE
                if name == "ula_ncm"
                else ULA_README_LOGIT_TEMPERATURE
            ),
            "temperature_source": (
                "public CLI default" if name == "ula_ncm" else "README example"
            ),
            "margin_threshold": ULA_MARGIN_THRESHOLD,
            "adjustment_scale": ULA_ADJUSTMENT_SCALE,
            "base_entropy_temperature": ULA_BASE_ENTROPY_TEMPERATURE,
            "entropy_slope": ULA_ENTROPY_SLOPE,
            "entropy_threshold": ULA_ENTROPY_THRESHOLD,
        }
    if name == "teen":
        return {
            **common,
            "implementation": "matched analytic TEEN prototype correction",
            "temperature": 16.0,
            "shift": 0.5,
        }
    if name == "shared_lda":
        return {
            **common,
            "implementation": "matched analytic shared-covariance LDA",
            "metric": lda_diagnostics,
        }
    if name == "bimc_sgl":
        return {
            **common,
            "implementation": "exact frozen legacy BiMC fused-only score path",
            "beta": float(cache["beta"]),
            "lambda_i": float(cache["lambda_i"]),
            "lambda_t": float(cache["lambda_t"]),
            "tau": float(cache["tau"]),
        }
    return {
        **common,
        "implementation": "exact frozen legacy BiMC-Ens build_ensemble_scores",
        "alpha": cfg_float(
            cfg.DATASET, "ENSEMBLE_ALPHA", cache.get("ensemble_alpha", 0.6)
        ),
        "beta": float(cache["beta"]),
        "lambda_i": float(cache["lambda_i"]),
        "lambda_t": float(cache["lambda_t"]),
        "tau": float(cache["tau"]),
        "gamma_base": cfg_float(
            cfg.TRAINER.BiMC, "GAMMA_BASE", cache.get("gamma_base", 1.0)
        ),
        "gamma_inc": cfg_float(
            cfg.TRAINER.BiMC, "GAMMA_INC", cache.get("gamma_inc", 1.0)
        ),
    }


def frozen_bimc_sgl_reference_scores(
    cache: dict,
    bundle,
    query: torch.Tensor,
    feats_by_class: dict,
    support_state: dict,
    task: int,
    count: int,
    num_base: int,
) -> torch.Tensor:
    """Call the archived fused scorer's own helpers as an independent parity path."""

    image = frozen.ref.build_base_protos(
        feats_by_class, int(cache["num_classes"])
    ).to(DEV)
    base = image[:num_base]
    for session in range(1, task + 1):
        for class_id in support_state["task_novel_classes"][session]:
            support = frozen.ref.norm_mean(
                support_state["support_by_class"][int(class_id)]
            ).to(DEV)
            image[int(class_id)] = frozen.ref.soft_calibrate(
                support.unsqueeze(0),
                base,
                float(cache["tau"]),
                float(cache["lambda_i"]),
            )[0]
    fused = frozen.ref.nrm(
        float(cache["beta"]) * bundle.t_inherited
        + (1.0 - float(cache["beta"])) * image
    )
    return torch.softmax(query @ fused[:count].T, dim=1)


def checkpoint(
    path: Path,
    dataset: str,
    seeds: list[int],
    rows: dict,
    anchor_configs: dict,
    operating: dict,
    artifacts: dict,
    runtime: float,
    integrity: dict,
    shots: int,
    operating_shots: int,
    support_map_dir: str,
    representation: str = "canonical deployed OpenAI CLIP ViT-B/16",
    backbone_bundle: str | None = None,
    pair_cache: str | None = None,
    support_corruption: str = "clean",
    rich_failure_profile: bool = False,
    novel_order: str | None = None,
    calibration_artifact: str | None = None,
    anchor_names: tuple[str, ...] = ANCHORS,
    variant: str = "repaired",
) -> None:
    arms = {}
    for name in anchor_names:
        arms[anchor_key(name)] = arm_payload(anchor_configs[name], rows[anchor_key(name)])
        arms[tiebreak_key(name)] = arm_payload(
            {
                "display_name": "%s + TIEBREAK" % DISPLAY_NAMES[name],
                "K": int(operating[name].K),
                "eta": float(operating[name].eta),
                "derivation": "independent labelled-base pseudo-FSCIL derivation",
                "derivation_artifact": artifacts[name],
                "fixed_method": (
                    "immutable final_tiebreak revision %r; public operating "
                    "configuration contains only K and eta" % METHOD_REVISION
                    if variant in FINAL_VARIANTS
                    else (
                        "immutable design_tiebreak structural key %r; public operating "
                        "configuration contains only K and eta" % variant
                    )
                ),
            },
            rows[tiebreak_key(name)],
        )
    payload = {
        "schema": "tiebreak_compact-multiscore-exact-eval-v1",
        "dataset": dataset,
        "variant": variant,
        "shots": int(shots),
        "operating_shots": int(operating_shots),
        "seeds": seeds,
        "completed_seeds": [row["seed"] for row in rows[anchor_key(anchor_names[0])]],
        "selected_anchors": list(anchor_names),
        "protocol": (
            "%d unchanged frozen-feature anchor(s): %s; independently base-derived "
            "compact TIEBREAK K and eta; exact matched seeds/supports/queries/order"
            % (len(anchor_names), ", ".join(anchor_names))
        ),
        "trained_comparators_run": False,
        "representation": representation,
        "backbone_bundle": backbone_bundle,
        "pair_cache": pair_cache,
        "prompt_member_sensitivity": pair_cache is not None,
        "support_corruption": support_corruption,
        "support_stress_test": support_corruption != "clean",
        "rich_failure_profile": bool(rich_failure_profile),
        "novel_order": novel_order,
        "class_order_sensitivity": novel_order is not None,
        "calibration_artifact": calibration_artifact,
        "base_only_calibrated_probabilities": calibration_artifact is not None,
        "prospective_backbone_sensitivity": backbone_bundle is not None,
        "support_map_dir": support_map_dir,
        "arms": arms,
        "integrity": integrity,
        "runtime_seconds": runtime,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(path)


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument(
        "--anchors",
        default=",".join(ANCHORS),
        help="comma-separated scorer subset; defaults to the canonical six",
    )
    parser.add_argument("--operating-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--support-map-dir", required=True)
    parser.add_argument(
        "--fdr-asset",
        help="frozen matched FDR description/keyword asset (required with --anchors fdr)",
    )
    parser.add_argument(
        "--backbone-bundle",
        help=(
            "representation-complete prospective bundle; omission evaluates "
            "the canonical deployed ViT-B/16 artifacts"
        ),
    )
    parser.add_argument(
        "--pair-cache",
        help=(
            "frozen prompt-member subset cache matching either the canonical "
            "dataset assets or --backbone-bundle"
        ),
    )
    parser.add_argument(
        "--support-corruption",
        default="clean",
        choices=(
            "clean",
            "drop_one",
            "duplicate_one",
            "cross_class_one",
            "base_mismatch_one",
            "antipodal_outlier_one",
        ),
    )
    parser.add_argument("--rich-failure-profile", action="store_true")
    parser.add_argument(
        "--novel-order",
        help="hash-frozen novel-class arrival-order manifest",
    )
    parser.add_argument(
        "--calibration-dir",
        help="directory of scorer-specific temperatures derived only from base pseudo-sessions",
    )
    parser.add_argument(
        "--variant",
        default="repaired",
        help="TIEBREAK structure to deploy; canonical reproduces the submitted rule",
    )
    args = parser.parse_args()
    if args.shots < 1:
        parser.error("--shots must be positive; zero-shot is a scorer-only control")
    try:
        variant = validate_variant(args.variant)
    except ValueError as error:
        parser.error(str(error))
    seeds = parse_seeds(args.seeds)
    try:
        anchor_names = parse_anchor_names(args.anchors)
    except ValueError as error:
        parser.error(str(error))
    if "fdr" in anchor_names and not args.fdr_asset:
        parser.error("--anchors containing fdr requires --fdr-asset")
    if "fdr" not in anchor_names and args.fdr_asset:
        parser.error("--fdr-asset is only valid when fdr is evaluated")
    dataset = args.dataset
    started = time.time()
    operating, artifacts, operating_shots = load_operating(
        Path(args.operating_dir),
        dataset,
        expected_backbone_bundle=args.backbone_bundle,
        expected_pair_cache=args.pair_cache,
        anchor_names=anchor_names,
        variant=variant,
    )
    calibration_temperatures = None
    calibration_artifact = None
    if args.calibration_dir:
        calibration_temperatures, calibration_artifact = load_calibration_temperatures(
            Path(args.calibration_dir), dataset, variant
        )

    spec = SPECS[dataset]
    cfg = frozen.ref.setup_cfg(
        str(ROOT / spec["data_cfg"]), str(ROOT / "configs/trainers/bimc.yaml")
    )
    cfg.defrost()
    cfg.SEED = int(seeds[0])
    cfg.DATASET.NUM_INC_SHOT = int(args.shots)
    cfg.TRAINER.BiMC.USING_ENSEMBLE = True
    cfg.DEVICE.GPU_ID = "0"
    cfg.freeze()
    frozen.ref.set_seed(int(seeds[0]))
    random.seed(int(seeds[0]))
    dm_zero = frozen.ref.DatasetManager(cfg)
    train_targets_np = np.asarray(dm_zero.train_targets)
    train_targets = torch.as_tensor(train_targets_np, device=DEV).long()

    if args.backbone_bundle and dataset != "miniimagenet":
        parser.error("the prospective backbone protocol is frozen to miniImageNet")
    if args.novel_order and (args.backbone_bundle or args.pair_cache):
        parser.error("class-order and backbone/prompt-member campaigns are separate")
    if args.novel_order and args.support_corruption != "clean":
        parser.error("class-order and support-corruption campaigns are separate")
    bundle = (
        BackboneBundle(
            args.backbone_bundle,
            need_maps=False,
            fill_missing_pair=True,
            pair_cache=args.pair_cache,
        )
        if args.backbone_bundle
        else Bundle(
            dataset,
            need_maps=False,
            fill_missing_pair=True,
            pair_cache=args.pair_cache,
        )
    )
    fdr_scorer = (
        FDRScorer(args.fdr_asset, dataset, bundle.train_f.device)
        if "fdr" in anchor_names
        else None
    )
    if fdr_scorer is not None:
        for name in anchor_names:
            if name != "fdr":
                continue
            derivation_payload = json.loads(
                Path(artifacts[name]).read_text()
            )
            if derivation_payload.get("fdr_asset_sha256") != fdr_scorer.asset_sha256:
                raise RuntimeError("FDR derivation/evaluation asset hash mismatch")
    representation = (
        "OpenAI CLIP %s (prospectively regenerated)" % bundle.backbone
        if args.backbone_bundle
        else "OpenAI CLIP ViT-B/16 (canonical deployed artifacts)"
    )
    if bundle.train_f.shape[0] != train_targets.numel():
        raise RuntimeError("feature/training-label row-count mismatch")
    canonical_train_targets = train_targets
    if args.backbone_bundle:
        cache = bundle.scorer_cache()
        pair = bundle.H_all
    else:
        cache = torch.load(
            ROOT / ("bimc_cache_%s.pt" % dataset),
            map_location="cpu",
            weights_only=False,
        )
        if args.pair_cache:
            pair = bundle.H_all
        else:
            pair = frozen.ref.load_pair(
                str(ROOT / spec["pair_cache"]), cache["text_features"]
            )
            if not torch.equal(pair, bundle.H_all):
                raise RuntimeError("TIEBREAK pair tensor differs from frozen legacy loader")
    order = None
    if args.novel_order:
        order = load_novel_order(
            args.novel_order,
            dataset,
            int(cache["num_base"]),
            int(cache["num_classes"]),
        )
        cache, pair = apply_novel_order(bundle, cache, pair, order)
        old_to_new = torch.tensor(order["old_to_new"], device=DEV).long()
        expected_train_targets = old_to_new[canonical_train_targets]
    else:
        expected_train_targets = canonical_train_targets
    if not torch.equal(bundle.tr_y, expected_train_targets):
        raise RuntimeError("feature bundle and benchmark training-label order mismatch")
    train_targets_np = bundle.tr_y.detach().cpu().numpy()
    feats_by_class, _ = frozen.ref.build_feature_maps(
        train_targets_np, bundle.train_f, DEV
    )
    num_base = int(cache["num_base"])
    if "shared_lda" in anchor_names:
        lda_metric, lda_diagnostics = target_shared_lda_metric(feats_by_class, num_base)
    else:
        lda_metric, lda_diagnostics = None, {}
    hycal_base_bank = (
        TargetBaseBank(bundle, feats_by_class, num_base)
        if "hycal" in anchor_names
        else None
    )
    anchor_configs = {
        name: _config_for_anchor(
            name, cache, cfg, lda_diagnostics, representation=representation
        )
        for name in anchor_names
    }
    if fdr_scorer is not None:
        anchor_configs["fdr"] = fdr_scorer.method_config(representation)

    keys = [key for name in anchor_names for key in (anchor_key(name), tiebreak_key(name))]
    rows = {key: [] for key in keys}
    output_path = Path(args.out)
    integrity = {
        "same_query_rows": True,
        "same_support_rows": True,
        "same_pair_tensor": True,
        "all_scores_finite": True,
        "session_zero_correction_zero": True,
        "session_zero_prediction_identity": True,
        "zero_eta_prediction_identity": True,
        "correction_bounded": True,
        "correction_zero_sum": True,
        "base_pair_differences_preserved": True,
        "final_invariant_tolerance": 2e-5,
        "final_invariants_applicable": variant in FINAL_VARIANTS,
        "final_method_revision": (
            METHOD_REVISION if variant in FINAL_VARIANTS else None
        ),
        "final_tie_policy": (
            "stable descending raw-score order; equal raw scores use class-column "
            "order; equal corrected scores prefer the resulting anchor order"
            if variant in FINAL_VARIANTS
            else None
        ),
        "final_shared_query_projection_cache": variant in FINAL_VARIANTS,
        "final_projection_reused_across_anchors": bool(
            variant in FINAL_VARIANTS and len(anchor_names) > 1
        ),
        "final_projection_kernel": (
            "original full pair-bank matrix multiplication"
            if variant in FINAL_VARIANTS
            else None
        ),
        "final_structure_refit_per_session": variant in FINAL_VARIANTS,
        "boundary_invariants_required": variant in BOUNDARY_PRESERVING_VARIANTS,
        "max_abs_correction": 0.0,
        "max_abs_correction_sum": 0.0,
        "max_abs_base_correction_range": 0.0,
        "support_manifest_exact": True,
        "support_manifest_validated_before_declared_corruption": True,
        "calibration_information_boundary_valid": bool(
            not args.calibration_dir or calibration_artifact is not None
        ),
        "representation_complete": bool(
            not args.backbone_bundle
            or bundle.payload.get("integrity", {}).get(
                "same_encoder_for_every_representation_dependent_tensor"
            )
        ),
        "backbone_bundle_integrity": (
            bundle.payload.get("integrity") if args.backbone_bundle else None
        ),
        "novel_order_manifest": (
            str(Path(args.novel_order).resolve()) if args.novel_order else None
        ),
        "novel_order_hash": order.get("order_sha256") if order else None,
        "support_manifests": [],
        "fdr_asset_valid": bool(
            fdr_scorer is None
            or (
                fdr_scorer.payload.get("reconstruction_status")
                == "matched_not_source_parity"
                and fdr_scorer.payload.get("audit", {}).get(
                    "all_classes_have_keywords"
                )
            )
        ),
        "fdr_asset": str(fdr_scorer.path) if fdr_scorer else None,
        "fdr_asset_sha256": fdr_scorer.asset_sha256 if fdr_scorer else None,
        "bimc_sgl_source_score_parity": {
            "checked": False,
            "implementation": (
                "run_testfree_threebranch_cifar100_promptcmp helpers mirroring "
                "models/bimc.py::soft_calibration and forward_ours"
            ),
            "max_abs": 0.0,
            "tolerance": 1e-6,
            "pass": False,
        },
        "obsolete_aggregate_not_used": (
            "OJCS-E024 support-only BiMC-Sgl summary is definition-incompatible "
            "with official VISION_CALIBRATION=True and is retained only as history"
        ),
    }
    for seed in seeds:
        cfg.defrost()
        cfg.SEED = int(seed)
        cfg.DATASET.NUM_INC_SHOT = int(args.shots)
        cfg.freeze()
        frozen.ref.set_seed(int(seed))
        random.seed(int(seed))
        dm = frozen.ref.DatasetManager(cfg)
        if order is None:
            support_state = frozen.ref.build_seed_support_state(dm, bundle.train_f)
            source_manifest = None
        else:
            support_state, source_manifest = ordered_support_state(
                Path(args.support_map_dir),
                dataset,
                int(args.shots),
                int(seed),
                bundle,
                order,
                dm.class_index_in_task,
            )
        if set(
            int(value.shape[0])
            for value in support_state["support_by_class"].values()
        ) != {int(args.shots)}:
            raise RuntimeError("target support does not match requested shot count")
        if order is None:
            integrity["support_manifests"].append(
                validate_support_manifest(
                    Path(args.support_map_dir),
                    dataset,
                    int(args.shots),
                    int(seed),
                    bundle,
                    support_state,
                )
            )
        else:
            integrity["support_manifests"].append(source_manifest)
        support_state = apply_declared_support_corruption(
            support_state,
            args.support_corruption,
            feats_by_class,
            num_base,
        )
        hycal_seed_bank = (
            hycal_base_bank.for_support(support_state)
            if hycal_base_bank is not None
            else None
        )

        metric_rows = {key: [] for key in keys}
        legacy_rows = {key: [] for key in keys}
        behavior = {name: _empty_behavior() for name in anchor_names}
        calibration_observations = {
            key: [] for key in keys
        } if calibration_temperatures is not None else None
        for task in range(dm.num_tasks):
            query, labels, exact_ensemble = frozen.ref.build_ensemble_scores(
                cache,
                dm,
                bundle.test_f,
                bundle.test_y,
                feats_by_class,
                support_state,
                task,
                cfg,
            )
            count = int(exact_ensemble.shape[1])
            ids = torch.arange(count, device=DEV)
            is_base = ids < num_base

            lab_by_class = {
                class_id: feats_by_class[class_id]
                for class_id in range(num_base)
            }
            for session in range(1, task + 1):
                for class_id in support_state["task_novel_classes"][session]:
                    lab_by_class[int(class_id)] = support_state[
                        "support_by_class"
                    ][int(class_id)]
            class_features = [lab_by_class[class_id] for class_id in range(count)]
            structure = build_structure(
                variant,
                pair[:count, :count],
                class_features,
                text_names=bundle.text_names[:count],
                is_base=is_base,
            )
            final_query_projections = (
                build_final_query_projections(query, structure.axes)
                if variant in FINAL_VARIANTS
                else None
            )

            for name in anchor_names:
                precomputed_hycal = (
                    hycal_seed_bank.scores(query, labels, count)
                    if name == "hycal" and hycal_seed_bank is not None
                    else None
                )
                precomputed_fdr = (
                    fdr_scorer.score(
                        query,
                        ids,
                        target_unit_prototypes(
                            feats_by_class,
                            support_state,
                            count=count,
                            num_base=num_base,
                        ),
                        is_base,
                    )
                    if name == "fdr" and fdr_scorer is not None
                    else None
                )
                scores = target_anchor_scores(
                    name,
                    bundle,
                    cache,
                    query,
                    feats_by_class,
                    support_state,
                    count,
                    num_base,
                    exact_ensemble,
                    lda_metric,
                    hycal_scores=precomputed_hycal,
                    fdr_scores=precomputed_fdr,
                )
                if not bool(torch.isfinite(scores).all()):
                    integrity["all_scores_finite"] = False
                    raise RuntimeError("non-finite anchor score: %s" % name)
                if name == "bimc_sgl":
                    reference_scores = frozen_bimc_sgl_reference_scores(
                        cache,
                        bundle,
                        query,
                        feats_by_class,
                        support_state,
                        task,
                        count,
                        num_base,
                    )
                    parity_delta = float(
                        (scores - reference_scores).abs().max().item()
                    )
                    parity = integrity["bimc_sgl_source_score_parity"]
                    parity["checked"] = True
                    parity["max_abs"] = max(parity["max_abs"], parity_delta)
                    parity["pass"] = parity["max_abs"] <= parity["tolerance"]
                    if not parity["pass"]:
                        raise RuntimeError(
                            "BiMC-Sgl source-score parity mismatch: %.9g"
                            % parity["max_abs"]
                        )
                anchor_prediction = ids[scores.argmax(1)]
                akey = anchor_key(name)
                metric_rows[akey].append(
                    precise_metric(anchor_prediction, labels, num_base)
                )
                legacy_rows[akey].append(
                    frozen.core.metric_row(anchor_prediction, labels, num_base, task)
                )

                corrected = apply_variant(
                    structure,
                    scores,
                    query,
                    ids,
                    is_base,
                    operating[name],
                    final_query_projections=final_query_projections,
                )
                if task == 0 and not bool((corrected.correction == 0).all()):
                    integrity["session_zero_correction_zero"] = False
                    raise RuntimeError("session-zero TIEBREAK correction must be zero")
                if (
                    variant in FINAL_VARIANTS
                    and task == 0
                    and not torch.equal(
                        corrected.prediction_classes, anchor_prediction
                    )
                ):
                    integrity["session_zero_prediction_identity"] = False
                    raise RuntimeError(
                        "session-zero final-TIEBREAK prediction must match the anchor"
                    )
                if (
                    variant in FINAL_VARIANTS
                    and float(operating[name].eta) == 0.0
                    and not torch.equal(
                        corrected.prediction_classes, anchor_prediction
                    )
                ):
                    integrity["zero_eta_prediction_identity"] = False
                    raise RuntimeError(
                        "zero-eta final-TIEBREAK prediction must match the anchor"
                    )
                maximum_correction = float(corrected.correction.abs().max().item())
                integrity["max_abs_correction"] = max(
                    integrity["max_abs_correction"], maximum_correction
                )
                if (
                    variant in FINAL_VARIANTS
                    and maximum_correction
                    > 1.0 + integrity["final_invariant_tolerance"]
                ):
                    integrity["correction_bounded"] = False
                    raise RuntimeError("TIEBREAK correction exceeded its unit bound")
                if hasattr(corrected, "max_abs_correction_sum"):
                    integrity["max_abs_correction_sum"] = max(
                        integrity["max_abs_correction_sum"],
                        float(corrected.max_abs_correction_sum),
                    )
                    integrity["max_abs_base_correction_range"] = max(
                        integrity["max_abs_base_correction_range"],
                        float(corrected.max_abs_base_correction_range),
                    )
                    if (
                        variant in BOUNDARY_PRESERVING_VARIANTS
                        and
                        corrected.max_abs_correction_sum
                        > integrity["final_invariant_tolerance"]
                    ):
                        integrity["correction_zero_sum"] = False
                        raise RuntimeError("final-TIEBREAK correction is not zero-sum")
                    if (
                        variant in BOUNDARY_PRESERVING_VARIANTS
                        and
                        corrected.max_abs_base_correction_range
                        > integrity["final_invariant_tolerance"]
                    ):
                        integrity["base_pair_differences_preserved"] = False
                        raise RuntimeError(
                            "final-TIEBREAK changed a base-pair correction difference"
                        )
                dkey = tiebreak_key(name)
                metric_rows[dkey].append(
                    precise_metric(corrected.prediction_classes, labels, num_base)
                )
                legacy_rows[dkey].append(
                    frozen.core.metric_row(
                        corrected.prediction_classes, labels, num_base, task
                    )
                )
                session_behavior = _behavior_row(
                    task,
                    labels,
                    anchor_prediction,
                    corrected,
                    operating[name].eta,
                    num_base,
                    scores=scores if args.rich_failure_profile else None,
                )
                _merge_behavior(behavior[name], session_behavior)
                if calibration_observations is not None:
                    calibration_observations[akey].append(
                        _calibration_observation(
                            corrected.standardized_anchor
                            / calibration_temperatures[name]["anchor"],
                            corrected.shortlist,
                            labels,
                            anchor_prediction,
                            num_base,
                            task,
                        )
                    )
                    calibration_observations[dkey].append(
                        _calibration_observation(
                            (
                                corrected.standardized_anchor
                                + float(operating[name].eta) * corrected.correction
                            )
                            / calibration_temperatures[name]["tiebreak"],
                            corrected.shortlist,
                            labels,
                            corrected.prediction_classes,
                            num_base,
                            task,
                        )
                    )

        for name in anchor_names:
            akey, dkey = anchor_key(name), tiebreak_key(name)
            anchor_summary = summarize_precise(
                seed, metric_rows[akey], legacy_rows[akey]
            )
            if calibration_observations is not None:
                anchor_summary["calibration"] = _calibration_summary(
                    calibration_observations[akey]
                )
            rows[akey].append(anchor_summary)
            tiebreak_summary = {
                **summarize_precise(seed, metric_rows[dkey], legacy_rows[dkey]),
                "behavior": _finalize_behavior(behavior[name]),
            }
            if calibration_observations is not None:
                tiebreak_summary["calibration"] = _calibration_summary(
                    calibration_observations[dkey]
                )
            rows[dkey].append(
                tiebreak_summary
            )
        checkpoint(
            output_path,
            dataset,
            seeds,
            rows,
            anchor_configs,
            operating,
            artifacts,
            time.time() - started,
            integrity,
            int(args.shots),
            int(operating_shots),
            str(Path(args.support_map_dir)),
            representation,
            str(Path(args.backbone_bundle).resolve()) if args.backbone_bundle else None,
            str(Path(args.pair_cache).resolve()) if args.pair_cache else None,
            args.support_corruption,
            args.rich_failure_profile,
            str(Path(args.novel_order).resolve()) if args.novel_order else None,
            calibration_artifact,
            anchor_names,
            variant,
        )
        print(
            "dataset=%s seed=%d " % (dataset, seed)
            + " ".join(
                "%s=%+.4f"
                % (
                    name,
                    rows[tiebreak_key(name)][-1]["avg"]
                    - rows[anchor_key(name)][-1]["avg"],
                )
                for name in anchor_names
            )
            + " elapsed=%.1fs" % (time.time() - started),
            flush=True,
        )

    boolean_gates = (
        "same_query_rows",
        "same_support_rows",
        "same_pair_tensor",
        "all_scores_finite",
        "session_zero_correction_zero",
        "session_zero_prediction_identity",
        "zero_eta_prediction_identity",
        "correction_bounded",
        "correction_zero_sum",
        "base_pair_differences_preserved",
        "support_manifest_exact",
        "support_manifest_validated_before_declared_corruption",
        "representation_complete",
        "calibration_information_boundary_valid",
        "fdr_asset_valid",
    )
    scorer_parity_pass = (
        bool(
            integrity["bimc_sgl_source_score_parity"]["checked"]
            and integrity["bimc_sgl_source_score_parity"]["pass"]
        )
        if "bimc_sgl" in anchor_names
        else True
    )
    integrity["all_pass"] = all(
        bool(integrity[key]) for key in boolean_gates
    ) and scorer_parity_pass
    checkpoint(
        output_path,
        dataset,
        seeds,
        rows,
        anchor_configs,
        operating,
        artifacts,
        time.time() - started,
        integrity,
        int(args.shots),
        int(operating_shots),
        str(Path(args.support_map_dir)),
        representation,
        str(Path(args.backbone_bundle).resolve()) if args.backbone_bundle else None,
        str(Path(args.pair_cache).resolve()) if args.pair_cache else None,
        args.support_corruption,
        args.rich_failure_profile,
        str(Path(args.novel_order).resolve()) if args.novel_order else None,
        calibration_artifact,
        anchor_names,
        variant,
    )
    print("wrote %s" % output_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
