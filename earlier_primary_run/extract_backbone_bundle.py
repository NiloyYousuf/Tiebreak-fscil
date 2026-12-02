#!/usr/bin/env python3
"""Build one representation-complete miniImageNet backbone artifact.

All representation-dependent inputs are regenerated with one OpenAI CLIP
model: full train/test image features, class-name text, every generic
description, and all three members of every directed comparative prompt.
Target labels are used only to verify row order and save the standard
evaluation labels; no target accuracy or TIEBREAK result is computed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


SCHEMA = "tiebreak_backbone-bundle-v1"
MODEL_TAGS = {
    "RN101": "rn101",
    "ViT-B/32": "vitb32",
    "ViT-B/16": "vitb16",
    "ViT-L/14": "vitl14",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_name(value: object) -> str:
    return " ".join(
        str(value).replace("_", " ").replace("-", " ").strip().lower().split()
    )


@torch.no_grad()
def encode_image_dataset(model, dataset, batch_size: int, workers: int, label: str):
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(workers),
        pin_memory=True,
        drop_last=False,
    )
    features, labels = [], []
    completed = 0
    for batch in loader:
        images = batch["image"].cuda(non_blocking=True)
        value = F.normalize(model.clip_model.encode_image(images).float(), dim=-1)
        features.append(value.cpu())
        labels.append(batch["label"].long().cpu())
        completed += int(images.shape[0])
        if completed == int(images.shape[0]) or completed == len(dataset) or completed % 4096 < images.shape[0]:
            print("%s=%d/%d" % (label, completed, len(dataset)), flush=True)
    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def encode_texts(model, clip_module, texts: list[str], batch_size: int, label: str):
    values = []
    for start in range(0, len(texts), int(batch_size)):
        stop = min(start + int(batch_size), len(texts))
        tokens = clip_module.tokenize(texts[start:stop], truncate=True).cuda()
        values.append(
            F.normalize(model.clip_model.encode_text(tokens).float(), dim=-1).cpu()
        )
        if start == 0 or stop == len(texts) or stop % 8192 < int(batch_size):
            print("%s=%d/%d" % (label, stop, len(texts)), flush=True)
    return torch.cat(values)


def cosine_bridge(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    if candidate.shape != reference.shape:
        return {
            "shape_match": False,
            "candidate_shape": list(candidate.shape),
            "reference_shape": list(reference.shape),
        }
    left = F.normalize(candidate.float(), dim=-1)
    right = F.normalize(reference.float(), dim=-1)
    cosine = (left * right).sum(-1)
    return {
        "shape_match": True,
        "max_abs": float((candidate.float() - reference.float()).abs().max()),
        "mean_cosine": float(cosine.mean()),
        "min_cosine": float(cosine.min()),
    }


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=tuple(MODEL_TAGS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-batch", type=int, default=96)
    parser.add_argument("--text-batch", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--prompt-source",
        default=(
            "experiments/ojcs_extensions_20260810/prompt_scope/source/"
            "miniimagenet_prompt_tensor_legacy.json"
        ),
    )
    args = parser.parse_args()
    if args.image_batch < 1 or args.text_batch < 1 or args.workers < 0:
        parser.error("batch sizes must be positive and workers nonnegative")

    root = Path(os.environ.get("BIMC_ROOT", "${BIMC_ROOT}"))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    os.chdir(root)
    sys.path.insert(0, str(root))
    local_datasets = types.ModuleType("datasets")
    local_datasets.__path__ = [str(root / "datasets")]
    sys.modules["datasets"] = local_datasets

    from datasets.data_manager import DatasetManager, TaskDataset
    from main import setup_cfg
    from models.bimc import BiMC
    from models.clip import clip
    from utils.util import set_gpu, set_seed

    cfg = setup_cfg(
        str(root / "configs/datasets/miniimagenet.yaml"),
        str(root / "configs/trainers/bimc.yaml"),
    )
    cfg.defrost()
    cfg.SEED = 1
    cfg.MODEL.BACKBONE.NAME = args.backbone
    cfg.DEVICE.GPU_ID = "0"
    cfg.freeze()
    set_seed(1)
    set_gpu("0")

    checkpoint_path = Path(clip._download(clip._MODELS[args.backbone]))
    model = BiMC(cfg, DatasetManager(cfg).template, cfg.DEVICE.DEVICE_NAME)
    model.eval()
    dm = DatasetManager(cfg)
    train_dataset = TaskDataset(
        np.asarray(dm.train_data), np.asarray(dm.train_targets), dm.test_transform
    )
    test_dataset = TaskDataset(
        np.asarray(dm.test_data), np.asarray(dm.test_targets), dm.test_transform
    )
    print(
        "backbone=%s image_batch=%d text_batch=%d" % (
            args.backbone,
            args.image_batch,
            args.text_batch,
        ),
        flush=True,
    )
    train_features, train_labels = encode_image_dataset(
        model, train_dataset, args.image_batch, args.workers, "train_images"
    )
    test_features, test_labels = encode_image_dataset(
        model, test_dataset, args.image_batch, args.workers, "test_images"
    )
    dimension = int(train_features.shape[1])

    class_names = list(map(str, dm.class_names))
    name_texts = []
    for class_name in class_names:
        cleaned = class_name.replace("_", " ").replace("-", " ")
        name_texts.extend(template.format(cleaned) for template in dm.template)
    name_members = encode_texts(
        model, clip, name_texts, args.text_batch, "class_name_text"
    ).view(len(class_names), len(dm.template), dimension)
    text_features = F.normalize(name_members.mean(1), dim=-1)

    description_path = Path(cfg.DATASET.GPT_PATH)
    if not description_path.is_absolute():
        description_path = root / description_path
    description_source = json.loads(description_path.read_text())
    description_lookup = {
        normalized_name(key): list(map(str, values))
        for key, values in description_source.items()
    }
    description_texts, description_targets, description_counts = [], [], []
    for class_id, class_name in enumerate(class_names):
        values = description_lookup.get(normalized_name(class_name), [])
        if not values:
            raise RuntimeError("missing descriptions for %r" % class_name)
        description_counts.append(len(values))
        description_texts.extend(values)
        description_targets.extend([class_id] * len(values))
    description_features = encode_texts(
        model, clip, description_texts, args.text_batch, "generic_descriptions"
    )
    description_targets_tensor = torch.tensor(description_targets, dtype=torch.long)
    description_proto_rows, resultant_rows = [], []
    for class_id in range(len(class_names)):
        block = description_features[description_targets_tensor == class_id]
        mean = block.mean(0)
        resultant_rows.append(mean.norm())
        description_proto_rows.append(F.normalize(mean, dim=0))
    description_proto = torch.stack(description_proto_rows)
    desc_resultant = torch.stack(resultant_rows)

    prompt_path = Path(args.prompt_source)
    if not prompt_path.is_absolute():
        prompt_path = root / prompt_path
    prompt_source = json.loads(prompt_path.read_text())
    source_names = list(prompt_source["metadata"]["class_list"])
    if [normalized_name(value) for value in source_names] != [
        normalized_name(value) for value in class_names
    ]:
        raise RuntimeError("comparative-prompt class order mismatch")
    pair_records, pair_texts = [], []
    pair_lookup = prompt_source["pairs"]
    member_count = None
    for source_id, source_name in enumerate(source_names):
        opponents = pair_lookup[source_name]
        for opponent_id, opponent_name in enumerate(source_names):
            if source_id == opponent_id:
                continue
            prompts = list(map(str, opponents[opponent_name]))
            if member_count is None:
                member_count = len(prompts)
            if len(prompts) != member_count or member_count < 1:
                raise RuntimeError("inconsistent comparative-prompt member count")
            pair_records.append((source_id, opponent_id))
            pair_texts.extend(prompts)
    pair_flat = encode_texts(
        model, clip, pair_texts, args.text_batch, "comparative_prompts"
    )
    pair_members = torch.zeros(
        len(class_names), len(class_names), int(member_count), dimension,
        dtype=torch.float16,
    )
    pair_proto = torch.zeros(len(class_names), len(class_names), dimension)
    offset = 0
    for source_id, opponent_id in pair_records:
        block = pair_flat[offset : offset + int(member_count)]
        offset += int(member_count)
        pair_members[source_id, opponent_id] = block.half()
        pair_proto[source_id, opponent_id] = F.normalize(block.mean(0), dim=0)
    if offset != pair_flat.shape[0]:
        raise RuntimeError("comparative-prompt encoding offset mismatch")

    canonical_features = torch.load(
        root / "dino_feats_cls_miniimagenet_clip_vitb16_R224.pt",
        map_location="cpu",
        weights_only=False,
    )
    canonical_cache = torch.load(
        root / "bimc_cache_miniimagenet.pt", map_location="cpu", weights_only=False
    )
    canonical_pair = torch.load(
        root / "external_prompts/miniimagenet_pair_proto_vitb16.pt",
        map_location="cpu",
        weights_only=False,
    )["pair_proto"]
    labels_match = bool(
        torch.equal(train_labels, torch.as_tensor(np.asarray(dm.train_targets)).long())
        and torch.equal(test_labels, canonical_features["tl"].long())
    )
    if not labels_match:
        raise RuntimeError("backbone image row order does not match canonical cache")

    bridge = {
        "label_order_match": labels_match,
        "canonical_comparison_applicable": args.backbone == "ViT-B/16",
    }
    if args.backbone == "ViT-B/16":
        bridge.update(
            train_features=cosine_bridge(train_features, canonical_features["train"]),
            test_features=cosine_bridge(test_features, canonical_features["test"]),
            class_text=cosine_bridge(text_features, canonical_cache["text_features"]),
            description_proto=cosine_bridge(
                description_proto, canonical_cache["description_proto"]
            ),
            pair_proto=cosine_bridge(pair_proto, canonical_pair),
        )

    cache_keys = (
        "num_base",
        "num_classes",
        "beta",
        "lambda_i",
        "lambda_t",
        "tau",
        "ensemble_alpha",
        "gamma_base",
        "gamma_inc",
    )
    payload = {
        **{
            key: canonical_cache[key]
            for key in cache_keys
            if key in canonical_cache
        },
        "schema": SCHEMA,
        "dataset": "miniimagenet",
        "backbone": args.backbone,
        "backbone_tag": MODEL_TAGS[args.backbone],
        "dimension": dimension,
        "train_features": train_features,
        "train_labels": train_labels,
        "test_features": test_features,
        "test_labels": test_labels,
        "text_features": text_features,
        "name_members": name_members.half(),
        "description_features": description_features,
        "description_targets": description_targets_tensor,
        "description_proto": description_proto,
        "desc_resultant": desc_resultant,
        "pair_proto": pair_proto,
        "pair_members": pair_members,
        "class_names": class_names,
        "class_index_in_task": [
            list(map(int, values)) for values in dm.class_index_in_task
        ],
        "template": list(dm.template),
        "description_counts": description_counts,
        "comparative_members_per_pair": int(member_count),
        "prompt_source": str(prompt_path),
        "description_source": str(description_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "implementation_sha256": sha256_file(Path(__file__)),
        "bridge_to_canonical_vitb16": bridge,
        "new_prompt_text_generated": False,
        "target_accuracy_opened": False,
        "runtime_seconds": time.time() - started,
        "integrity": {
            "same_encoder_for_every_representation_dependent_tensor": True,
            "train_label_order_match": labels_match,
            "test_label_order_match": labels_match,
            "all_features_finite": bool(
                torch.isfinite(train_features).all()
                and torch.isfinite(test_features).all()
                and torch.isfinite(text_features).all()
                and torch.isfinite(description_features).all()
                and torch.isfinite(pair_proto).all()
            ),
            "all_directed_pairs_present": len(pair_records)
            == len(class_names) * (len(class_names) - 1),
            "all_pass": True,
        },
    }
    if not all(
        bool(payload["integrity"][key])
        for key in (
            "same_encoder_for_every_representation_dependent_tensor",
            "train_label_order_match",
            "test_label_order_match",
            "all_features_finite",
            "all_directed_pairs_present",
        )
    ):
        raise RuntimeError("backbone artifact integrity failure")

    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    manifest = {
        "schema": "tiebreak_backbone-bundle-manifest-v1",
        "artifact": str(output),
        "artifact_sha256": sha256_file(output),
        "dataset": payload["dataset"],
        "backbone": payload["backbone"],
        "dimension": dimension,
        "shapes": {
            key: list(payload[key].shape)
            for key in (
                "train_features",
                "test_features",
                "text_features",
                "description_features",
                "pair_proto",
                "pair_members",
            )
        },
        "source_hashes": {
            "prompt_source": sha256_file(prompt_path),
            "description_source": sha256_file(description_path),
            "checkpoint": payload["checkpoint_sha256"],
        },
        "bridge_to_canonical_vitb16": bridge,
        "runtime_seconds": payload["runtime_seconds"],
        "all_pass": True,
    }
    manifest_path = output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        json.dumps(
            {
                "artifact": str(output),
                "manifest": str(manifest_path),
                "backbone": args.backbone,
                "runtime_seconds": payload["runtime_seconds"],
                "all_pass": True,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
