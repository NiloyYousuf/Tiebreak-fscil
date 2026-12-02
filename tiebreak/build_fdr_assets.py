"""Build leakage-free text/keyword assets for the matched FDR reconstruction.

The official FDR release does not include its LLM-produced CSV files.  We use
the project's pre-existing class-name-only description banks, choose concise
descriptions deterministically, and derive transferable visual keywords with
a fixed lexical rule.  No image, support, query, label, or performance value
is inspected while constructing this asset.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import random
import re
from pathlib import Path

import clip
from nltk.stem import PorterStemmer
import numpy as np
import torch
import torch.nn.functional as F

from core import DEV, ROOT, SPECS, frozen
from fdr_anchor import ASSET_SCHEMA, sha256_file


INFORMATION_BOUNDARY = (
    "class names and pre-existing class-name-only descriptions; no target "
    "images, supports, queries, labels, or performance"
)
OFFICIAL_REPOSITORY_COMMIT = "4c50adc"

# Function/content words and prompt boilerplate cannot identify a visual
# segment.  This list is frozen in code and never adapted to results.
STOPWORDS = {
    "about", "above", "across", "after", "again", "against", "also", "among",
    "another", "around", "because", "been", "being", "below", "between", "both",
    "called", "characteristic", "characteristics", "class", "commonly", "could",
    "depicted", "depicts", "distinctive", "during", "each", "either", "especially",
    "feature", "features", "found", "from", "front", "have", "having", "identifying",
    "image", "including", "into", "itself", "known", "like", "likely", "many",
    "might", "more", "most", "often", "other", "photo", "photograph", "pictured",
    "primarily", "several", "should", "similar", "some", "species", "such", "than",
    "that", "their", "them", "there", "these", "they", "this", "those", "through",
    "typically", "usually", "variety", "very", "when", "where", "which", "while",
    "with", "would", "your", "animal", "bird", "object", "counterpart", "indicating",
    "approximately", "appearance", "appears", "seen", "show", "shows", "named",
    "name", "type", "types", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "inch", "inches", "feet", "foot", "long", "length",
    "the", "and", "for", "are", "was", "were", "has", "had", "its", "can", "may",
    "but", "not", "all", "any", "our", "out", "over", "under", "only", "toward",
    "towards", "onto", "upon", "within", "without", "what", "who", "whose", "why",
    "how", "his", "her", "hers", "him", "she", "you", "your", "yours", "we", "us",
    "is", "am", "be", "do", "does", "did", "of", "to", "in", "on", "at", "by",
    "as", "an", "a", "or", "if", "then", "so", "than", "per", "via"
}

# These generic visual terms are ranked ahead of incidental nouns when both
# occur in the frozen descriptions.  The vocabulary is dataset-independent.
VISUAL_HINTS = {
    "black", "white", "red", "green", "blue", "yellow", "brown", "gray", "grey",
    "orange", "pink", "purple", "golden", "dark", "light", "bright", "pale",
    "round", "rounded", "square", "rectangular", "triangular", "curved", "straight",
    "flat", "thick", "thin", "wide", "narrow", "short", "large", "small", "tall",
    "body", "head", "neck", "tail", "wing", "wings", "beak", "bill", "eye", "eyes",
    "leg", "legs", "feet", "fur", "feather", "feathers", "plumage", "stripe",
    "striped", "streak", "streaked", "spot", "spotted", "patch", "pattern",
    "metal", "metallic", "wood", "wooden", "plastic", "glass", "fabric", "surface",
    "wheel", "wheels", "handle", "screen", "frame", "stem", "leaf", "leaves",
    "petal", "petals", "horn", "horns", "shell", "fin", "fins", "texture", "shape"
}


def normalized_lookup_key(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def normalized_keyword(value: str, stemmer: PorterStemmer) -> str:
    words = re.findall(r"[a-z]+", value.casefold().replace("-", " "))
    return " ".join(stemmer.stem(word) for word in words)


def class_names(dataset: str) -> tuple[list[str], int]:
    spec = SPECS[dataset]
    cfg = frozen.ref.setup_cfg(
        str(ROOT / spec["data_cfg"]), str(ROOT / "configs/trainers/bimc.yaml")
    )
    cfg.defrost()
    cfg.SEED = 1
    cfg.DATASET.NUM_INC_SHOT = 5
    cfg.DEVICE.GPU_ID = "0"
    cfg.freeze()
    manager = frozen.ref.DatasetManager(cfg)
    names = list(manager.class_names)
    base_count = len(manager.class_index_in_task[0])
    return names, int(base_count)


def fits_clip(text: str) -> bool:
    try:
        clip.tokenize([text], truncate=False)
        return True
    except RuntimeError:
        return False


def concise_description(class_name: str, candidates: list[str], max_sentences: int) -> str:
    cleaned = [" ".join(str(value).split()) for value in candidates if str(value).strip()]
    if not cleaned:
        return "A visual instance of %s." % class_name
    chosen: list[str] = []
    for sentence in cleaned[:12]:
        proposal = " ".join(chosen + [sentence])
        if fits_clip("%s: %s" % (class_name, proposal)):
            chosen.append(sentence)
        if len(chosen) >= max_sentences:
            break
    if chosen:
        return " ".join(chosen)

    words = cleaned[0].split()
    while words and not fits_clip("%s: %s" % (class_name, " ".join(words))):
        words.pop()
    return " ".join(words) if words else "A visual instance of %s." % class_name


def keyword_token_index(tokenizer, text: str, keyword: str) -> int | None:
    text_tokens = tokenizer.encode(text)
    keyword_tokens = [
        token for token in tokenizer.encode(keyword) if token not in (0, 49406, 49407)
    ]
    if not keyword_tokens:
        return None
    for index in range(len(text_tokens) - len(keyword_tokens) + 1):
        if text_tokens[index : index + len(keyword_tokens)] == keyword_tokens:
            # The released code records only the first token position even for
            # a multi-token keyword; we preserve that behavior.
            return index
    return None


def select_keywords(
    class_name: str,
    class_text: str,
    document_frequency: Counter,
    tokenizer,
    stemmer: PorterStemmer,
    maximum: int,
) -> list[str]:
    class_stems = {
        stemmer.stem(word)
        for word in re.findall(r"[a-z]+", class_name.casefold().replace("-", " "))
    }
    candidates: dict[str, tuple[str, int]] = {}
    for position, surface in enumerate(
        re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", class_text)
    ):
        lowered = surface.casefold()
        key = normalized_keyword(lowered, stemmer)
        component_stems = set(key.split())
        if (
            len(lowered.replace("-", "")) < 3
            or lowered in STOPWORDS
            or not key
            or component_stems.issubset(class_stems)
            or key in candidates
            or keyword_token_index(tokenizer, class_text, lowered) is None
        ):
            continue
        candidates[key] = (lowered, position)

    def rank(item: tuple[str, tuple[str, int]]) -> tuple[int, int, int, str]:
        key, (surface, position) = item
        return (
            int(surface in VISUAL_HINTS or key in VISUAL_HINTS),
            int(document_frequency[key] > 1),
            min(int(document_frequency[key]), 50) * 1000 - position,
            key,
        )

    ordered = sorted(candidates.items(), key=rank, reverse=True)
    return [surface for _key, (surface, _position) in ordered[:maximum]]


@torch.no_grad()
def description_features(model, class_texts: list[str], batch_size: int = 128) -> torch.Tensor:
    output = []
    for start in range(0, len(class_texts), batch_size):
        tokens = clip.tokenize(class_texts[start : start + batch_size]).to(DEV)
        output.append(model.encode_text(tokens).float().cpu())
    return F.normalize(torch.cat(output), dim=-1)


@torch.no_grad()
def keyword_masks(
    model,
    tokenizer,
    class_text: str,
    keywords: list[str],
    top_q: int,
) -> torch.Tensor:
    tokens = clip.tokenize([class_text]).to(DEV)
    x = model.token_embedding(tokens).to(model.dtype)
    x = x + model.positional_embedding.to(model.dtype)
    x = x.permute(1, 0, 2)
    for layer in model.transformer.resblocks[:-1]:
        x = layer(x)
    x = x.float()
    eos_index = int((tokens[0] == 49407).nonzero(as_tuple=False)[0])
    all_token_features = x[1:eos_index, 0]
    eos_feature = x[eos_index, 0]

    projection = model.transformer.resblocks[-1].attn.in_proj_weight.float()
    query_weight, key_weight, value_weight = projection.chunk(3, dim=0)
    query = F.linear(eos_feature.unsqueeze(0), query_weight)
    key = F.linear(all_token_features, key_weight)
    value = F.linear(all_token_features, value_weight)
    attention = torch.softmax(
        (query @ key.transpose(0, 1)) / math.sqrt(float(eos_feature.numel())), dim=-1
    )
    contributions = torch.softmax(value * attention.transpose(0, 1), dim=0)

    masks = []
    width = min(int(top_q), int(contributions.shape[1]))
    for keyword in keywords:
        position = keyword_token_index(tokenizer, class_text, keyword)
        if position is None or position >= contributions.shape[0]:
            raise RuntimeError("keyword %r was not aligned in %r" % (keyword, class_text))
        influence = contributions[position]
        dimensions = torch.topk(influence.abs(), k=width).indices
        mask = torch.zeros(influence.shape[0], device=DEV, dtype=torch.bool)
        mask[dimensions] = True
        masks.append(mask.cpu())
    if not masks:
        return torch.empty((0, int(contributions.shape[1])), dtype=torch.bool)
    return torch.stack(masks)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--description-json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--top-q", type=int, default=50)
    parser.add_argument("--top-r", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--softmax-temperature", type=float, default=16.0)
    parser.add_argument("--max-keywords", type=int, default=12)
    parser.add_argument("--max-sentences", type=int, default=3)
    args = parser.parse_args()
    if args.top_q < 1 or args.top_r < 1 or args.max_keywords < 1:
        parser.error("top-q, top-r, and max-keywords must be positive")
    if not (0 <= args.alpha <= 1) or args.softmax_temperature <= 0:
        parser.error("invalid FDR interpolation or temperature")

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    source_path = Path(args.description_json).resolve()
    descriptions = json.loads(source_path.read_text())
    if not isinstance(descriptions, dict):
        raise RuntimeError("description bank must be keyed by class name")
    normalized_source = {
        normalized_lookup_key(name): values for name, values in descriptions.items()
    }
    names, base_count = class_names(args.dataset)
    missing = [
        name for name in names if normalized_lookup_key(name) not in normalized_source
    ]
    if missing:
        raise RuntimeError("description bank misses canonical classes: %s" % missing[:10])

    concise = [
        concise_description(
            name,
            normalized_source[normalized_lookup_key(name)],
            max_sentences=args.max_sentences,
        )
        for name in names
    ]
    class_texts = ["%s: %s" % pair for pair in zip(names, concise)]
    stemmer = PorterStemmer()
    document_frequency: Counter = Counter()
    for name, text_value in zip(names, class_texts):
        name_stems = {
            stemmer.stem(word)
            for word in re.findall(r"[a-z]+", name.casefold().replace("-", " "))
        }
        seen = set()
        for word in re.findall(r"[a-z]+(?:-[a-z]+)?", text_value.casefold()):
            key = normalized_keyword(word, stemmer)
            if word not in STOPWORDS and key and not set(key.split()).issubset(name_stems):
                seen.add(key)
        document_frequency.update(seen)

    print("loading frozen OpenAI CLIP ViT-B/16", flush=True)
    model, _preprocess = clip.load("ViT-B/16", device=DEV, jit=False)
    model.eval()
    tokenizer = clip.simple_tokenizer.SimpleTokenizer()
    selected = [
        select_keywords(
            name,
            text_value,
            document_frequency,
            tokenizer,
            stemmer,
            maximum=args.max_keywords,
        )
        for name, text_value in zip(names, class_texts)
    ]
    if any(not values for values in selected):
        empty = [names[index] for index, values in enumerate(selected) if not values]
        raise RuntimeError("keyword extraction yielded empty classes: %s" % empty)

    text_features = description_features(model, class_texts)
    records = []
    for class_id, (name, description, text_value, keywords) in enumerate(
        zip(names, concise, class_texts, selected)
    ):
        masks = keyword_masks(model, tokenizer, text_value, keywords, args.top_q)
        normalized = [normalized_keyword(value, stemmer) for value in keywords]
        records.append(
            {
                "class_id": class_id,
                "class_name": name,
                "description": description,
                "class_text": text_value,
                "keywords": keywords,
                "normalized_keywords": normalized,
                "keyword_masks": masks,
            }
        )
        print(
            "dataset=%s class=%d/%d keywords=%d"
            % (args.dataset, class_id + 1, len(names), len(keywords)),
            flush=True,
        )

    base_keywords = {
        keyword
        for record in records[:base_count]
        for keyword in record["normalized_keywords"]
    }
    novel_transfer_counts = [
        sum(keyword in base_keywords for keyword in record["normalized_keywords"])
        for record in records[base_count:]
    ]
    class_text_digest = hashlib.sha256(
        json.dumps(class_texts, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    payload = {
        "schema": ASSET_SCHEMA,
        "dataset": args.dataset,
        "num_classes": len(names),
        "num_base": base_count,
        "backbone": "OpenAI CLIP ViT-B/16",
        "description_features": text_features,
        "classes": records,
        "config": {
            "top_q": int(args.top_q),
            "top_r": int(args.top_r),
            "alpha": float(args.alpha),
            "softmax_temperature": float(args.softmax_temperature),
            "max_keywords": int(args.max_keywords),
            "max_sentences": int(args.max_sentences),
            "top_r_weighting": "released-source zero-fill then global softmax",
        },
        "description_source": str(source_path),
        "description_source_sha256": sha256_file(source_path),
        "class_text_sha256": class_text_digest,
        "official_repository": "https://github.com/herb1999/FDR",
        "official_repository_commit": OFFICIAL_REPOSITORY_COMMIT,
        "reconstruction_status": "matched_not_source_parity",
        "information_boundary": INFORMATION_BOUNDARY,
        "keyword_rule": (
            "fixed lexical extraction from concise pre-existing descriptions; "
            "Porter-normalized, transferable visual terms prioritized"
        ),
        "audit": {
            "all_classes_have_descriptions": True,
            "all_classes_have_keywords": True,
            "class_order_canonical": True,
            "keyword_mask_width": int(text_features.shape[1]),
            "novel_classes": len(novel_transfer_counts),
            "novel_classes_with_base_transfer_keyword": sum(
                value > 0 for value in novel_transfer_counts
            ),
            "minimum_transfer_keywords_per_novel": min(novel_transfer_counts),
            "mean_transfer_keywords_per_novel": (
                sum(novel_transfer_counts) / len(novel_transfer_counts)
            ),
        },
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    print(json.dumps(payload["audit"], indent=1), flush=True)
    print("wrote %s sha256=%s" % (output, sha256_file(output)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
