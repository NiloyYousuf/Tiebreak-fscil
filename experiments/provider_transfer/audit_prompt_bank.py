#!/usr/bin/env python3
"""Deterministic text-level audit of the four frozen comparative-prompt banks.

The audit reads only the frozen JSON banks.  It performs no generation, no API
call, no encoding, and no accuracy computation, so it cannot influence any
frozen result; it re-derives the quality-contract statistics that the
supplementary material reports.

The lexical predicates below are copies of the ones the generator enforces in
``prompt-generation/disc_prompt_generator.py`` so that the audit measures the
contract that was actually declared, not a paraphrase of it.

Usage::

    python3 audit_ojcs_prompt_banks.py \
        --canonical-dir ../../final-prompts \
        --dogs-bank /path/to/stanford_dogs_pair_prompts_external_unchanged.json \
        --output results/OJCS-PROMPTS/prompt_bank_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

# Word, negation, and meta-language predicates copied verbatim from the
# generator's validator (disc_prompt_generator.py).
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|without|unlike|versus|vs|instead\s+of|rather\s+than|"
    r"lack(?:s|ing|ed)?|absen(?:t|ce)|except(?:ing)?)\b",
    re.IGNORECASE,
)
_META_RE = re.compile(
    r"\b(?:contrast\s+class|target\s+class|distinguished\s+from|compared\s+(?:to|with))\b",
    re.IGNORECASE,
)

# Declared word bands.  General datasets use the 18-32 band of the user prompt;
# fine-grained datasets use 24-42.  The Dogs bank records its own band.
GENERAL_BAND = (18, 32)
FINE_GRAINED_BAND = (24, 42)

# Deterministic closed-class stop list used only for the content-token
# statistics.  It contains no dataset-specific or attribute word.
STOPWORDS = frozenset(
    """a an and are as at be been by for from has have in into is it its of on
    or that the their there these this to with while its it's over under across
    along around near beside between above below through against toward towards
    up down out off very also both each other another same such more most
    than then when where which who whom whose what how all any some one two
    three both few many much s t d ll m o re ve y""".split()
)

MAX_JACCARD = 0.86  # generator's near-duplicate threshold


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    return " ".join(token.lower() for token in _WORD_RE.findall(text))


def phrase_pattern(phrase: str) -> re.Pattern[str]:
    tokens = _WORD_RE.findall(phrase)
    if not tokens:
        return re.compile(r"(?!)")
    between = r"(?:[\s_\-]+)"
    return re.compile(
        r"(?<![A-Za-z0-9])" + between.join(map(re.escape, tokens)) + r"(?![A-Za-z0-9])",
        re.I,
    )


def mentions(text: str, phrase: str) -> bool:
    return bool(phrase_pattern(phrase).search(text))


def token_set(text: str) -> frozenset[str]:
    return frozenset(normalize_text(text).split())


def content_tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in normalize_text(text).split() if t not in STOPWORDS)


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / max(1, len(left | right))


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.fmean(values) if values else float("nan")


def pretty(name: str) -> str:
    return str(name).replace("_", " ").strip()


def audit_bank(
    path: Path,
    *,
    key: str,
    band: tuple[int, int],
    label: str,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    pairs = payload["pairs"]
    classes = list(metadata["class_list"])
    n_classes = len(classes)

    min_words, max_words = band

    # ---- coverage -------------------------------------------------------
    expected_directions = n_classes * (n_classes - 1)
    directions: list[tuple[str, str, list[str]]] = []
    missing: list[tuple[str, str]] = []
    bad_member_count = 0
    for target in classes:
        row = pairs.get(target, {})
        for contrast in classes:
            if target == contrast:
                continue
            captions = row.get(contrast)
            if not captions:
                missing.append((target, contrast))
                continue
            if len(captions) != 3:
                bad_member_count += 1
            directions.append((target, contrast, list(captions)))

    # ---- per-caption contract checks -----------------------------------
    word_counts: list[int] = []
    per_member_words: dict[int, list[int]] = {0: [], 1: [], 2: []}
    per_member_named: dict[int, list[int]] = {0: [], 1: [], 2: []}
    in_band = 0
    target_named = 0
    head_noun_named = 0
    contrast_leaks = 0
    contrast_leak_examples: list[dict[str, Any]] = []
    negation_hits: list[dict[str, Any]] = []
    meta_hits = 0
    caption_total = 0
    caption_counter: Counter[str] = Counter()
    vocabulary: Counter[str] = Counter()

    # ---- within-direction diversity -------------------------------------
    exact_dup_directions = 0
    near_dup_directions = 0
    within_jaccards: list[float] = []

    # ---- pair-conditionality -------------------------------------------
    descriptor: dict[str, dict[str, frozenset[str]]] = {c: {} for c in classes}

    for target, contrast, captions in directions:
        pretty_target = pretty(target)
        pretty_contrast = pretty(contrast)
        head_noun = pretty_target.split()[-1] if pretty_target.split() else pretty_target
        normalized = [normalize_text(c) for c in captions]
        if len(set(normalized)) != len(normalized):
            exact_dup_directions += 1
        sets = [token_set(c) for c in captions]
        worst = 0.0
        for left, right in itertools.combinations(sets, 2):
            score = jaccard(left, right)
            within_jaccards.append(score)
            worst = max(worst, score)
        if worst > MAX_JACCARD:
            near_dup_directions += 1

        union: set[str] = set()
        for index, caption in enumerate(captions):
            caption_total += 1
            caption_counter[caption] += 1
            words = _WORD_RE.findall(caption)
            word_counts.append(len(words))
            if index in per_member_words:
                per_member_words[index].append(len(words))
            if min_words <= len(words) <= max_words:
                in_band += 1
            named = mentions(caption, pretty_target) or mentions(caption, target)
            target_named += named
            if index in per_member_named:
                per_member_named[index].append(int(named))
            if named or mentions(caption, head_noun):
                head_noun_named += 1
            if mentions(caption, pretty_contrast) or mentions(caption, contrast):
                contrast_leaks += 1
                if len(contrast_leak_examples) < 30:
                    contrast_leak_examples.append(
                        {
                            "target": target,
                            "contrast": contrast,
                            "member": index,
                            "caption": caption,
                        }
                    )
            if _NEGATION_RE.search(caption):
                negation_hits.append(
                    {
                        "target": target,
                        "contrast": contrast,
                        "member": index,
                        "matches": sorted(
                            {m.group(0).lower() for m in _NEGATION_RE.finditer(caption)}
                        ),
                        "words": len(words),
                    }
                )
            if _META_RE.search(caption):
                meta_hits += 1
            tokens = content_tokens(caption)
            vocabulary.update(tokens)
            union |= tokens
        descriptor[target][contrast] = frozenset(union)

    # pair-conditionality: how much does the description of a fixed target
    # change when only the contrast changes?
    within_target_jaccard: list[float] = []
    conditional_token_fraction: list[float] = []
    descriptor_sizes: list[int] = []
    for target in classes:
        rows = [descriptor[target][c] for c in classes if c != target and c in descriptor[target]]
        if len(rows) < 2:
            continue
        descriptor_sizes.extend(len(r) for r in rows)
        for left, right in itertools.combinations(rows, 2):
            within_target_jaccard.append(jaccard(left, right))
        frequency: Counter[str] = Counter()
        for row in rows:
            frequency.update(row)
        half = len(rows) / 2.0
        for row in rows:
            if not row:
                continue
            rare = sum(1 for token in row if frequency[token] < half)
            conditional_token_fraction.append(rare / len(row))

    # cross-target baseline on a deterministic, order-fixed subsample: the
    # first contrast row of every class, all pairs of classes.
    cross_target_jaccard: list[float] = []
    anchors = []
    for target in classes:
        row = descriptor.get(target, {})
        for contrast in classes:
            if contrast in row:
                anchors.append(row[contrast])
                break
    for left, right in itertools.combinations(anchors, 2):
        cross_target_jaccard.append(jaccard(left, right))

    # opponent-direction text overlap: (i,j) versus (j,i)
    opponent_jaccard: list[float] = []
    for i, target in enumerate(classes):
        for contrast in classes[i + 1 :]:
            forward = descriptor.get(target, {}).get(contrast)
            reverse = descriptor.get(contrast, {}).get(target)
            if forward is not None and reverse is not None:
                opponent_jaccard.append(jaccard(forward, reverse))

    reused = sum(count for caption, count in caption_counter.items() if count > 1)
    return {
        "label": label,
        "key": key,
        "file": path.name,
        "sha256": sha256_file(path),
        "recorded_settings": {
            k: v
            for k, v in metadata.items()
            if k
            not in {"class_list", "synsets", "sessions", "n_pairs", "n_prompts", "n_classes"}
        },
        "declared_word_band": [min_words, max_words],
        "coverage": {
            "classes": n_classes,
            "expected_directions": expected_directions,
            "present_directions": len(directions),
            "missing_directions": len(missing),
            "directions_without_three_members": bad_member_count,
            "captions": caption_total,
        },
        "contract": {
            "target_named_captions": target_named,
            "target_named_rate": target_named / caption_total,
            "target_named_rate_per_member": {
                str(k + 1): mean(v) for k, v in per_member_named.items() if v
            },
            "head_noun_named_captions": head_noun_named,
            "head_noun_named_rate": head_noun_named / caption_total,
            "contrast_leak_captions": contrast_leaks,
            "contrast_leak_rate": contrast_leaks / caption_total,
            "contrast_leak_examples": contrast_leak_examples,
            "negation_captions": len(negation_hits),
            "negation_rate": len(negation_hits) / caption_total,
            "meta_language_captions": meta_hits,
            "in_band_captions": in_band,
            "in_band_rate": in_band / caption_total,
            "negation_examples": negation_hits[:20],
            "negation_lexeme_counts": dict(
                Counter(m for hit in negation_hits for m in hit["matches"]).most_common()
            ),
        },
        "length": {
            "mean_words": mean(word_counts),
            "sd_words": statistics.pstdev(word_counts) if len(word_counts) > 1 else 0.0,
            "min_words": min(word_counts),
            "max_words": max(word_counts),
            "median_words": statistics.median(word_counts),
            "per_member_mean_words": {
                str(k + 1): mean(v) for k, v in per_member_words.items() if v
            },
        },
        "diversity": {
            "distinct_captions": len(caption_counter),
            "reused_caption_instances": reused,
            "reused_caption_rate": reused / caption_total,
            "directions_with_exact_duplicate_members": exact_dup_directions,
            "directions_over_jaccard_threshold": near_dup_directions,
            "mean_within_direction_member_jaccard": mean(within_jaccards),
            "content_vocabulary": len(vocabulary),
            "content_token_instances": sum(vocabulary.values()),
            "type_token_ratio": len(vocabulary) / max(1, sum(vocabulary.values())),
            "top_content_tokens": vocabulary.most_common(25),
        },
        "pair_conditionality": {
            "mean_descriptor_tokens": mean(descriptor_sizes),
            "mean_within_target_descriptor_jaccard": mean(within_target_jaccard),
            "mean_cross_target_descriptor_jaccard": mean(cross_target_jaccard),
            "mean_contrast_conditional_token_fraction": mean(conditional_token_fraction),
            "mean_opponent_direction_jaccard": mean(opponent_jaccard),
            "within_target_pairs_compared": len(within_target_jaccard),
            "cross_target_pairs_compared": len(cross_target_jaccard),
            "opponent_pairs_compared": len(opponent_jaccard),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--dogs-bank", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = [
        ("cifar100", "CIFAR-100", "cifar100_prompt_tensor_legacy.json", GENERAL_BAND),
        ("cub200", "CUB-200", "cub200_prompt_tensor_legacy.json", FINE_GRAINED_BAND),
        (
            "miniimagenet",
            "miniImageNet",
            "miniimagenet_prompt_tensor_legacy.json",
            GENERAL_BAND,
        ),
    ]

    banks = []
    for key, label, filename, band in plan:
        path = args.canonical_dir / filename
        print(f"auditing {label} ({path})", flush=True)
        banks.append(audit_bank(path, key=key, band=band, label=label))

    if args.dogs_bank is not None:
        print(f"auditing Stanford Dogs ({args.dogs_bank})", flush=True)
        banks.append(
            audit_bank(
                args.dogs_bank,
                key="stanford_dogs",
                band=FINE_GRAINED_BAND,
                label="Stanford Dogs (external)",
            )
        )

    document = {
        "schema": "ojcs-prompt-bank-text-audit-v1",
        "reads_only_frozen_prompt_json": True,
        "uses_images_features_labels_or_accuracy": False,
        "negation_regex": _NEGATION_RE.pattern,
        "meta_regex": _META_RE.pattern,
        "jaccard_threshold": MAX_JACCARD,
        "stopwords": sorted(STOPWORDS),
        "banks": banks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
