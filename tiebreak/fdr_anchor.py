"""Matched frozen-feature reconstruction of the ICCV 2025 FDR scorer.

The upstream FDR repository omits the class-description/keyword files and is
not directly executable.  This module therefore consumes an explicitly
versioned asset built from class-name-only descriptions that predate this
comparison.  It follows the released ``keyword_seg_calibration`` computation:

* frozen CLIP description embeddings and last-text-block keyword masks;
* holistic base-prototype transport for each novel prototype;
* iterative keyword-segment recomposition from base prototypes; and
* cosine scoring without target-query adaptation.

The reconstruction status and every text/configuration hash are carried in
the asset and subsequently copied into result files.  It must not be described
as source-code parity with the unpublished author assets.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F


ASSET_SCHEMA = "venue-fdr-matched-assets-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FDRScorer:
    """Frozen FDR prototype scorer backed by a hash-recorded text asset."""

    def __init__(
        self,
        path: str | Path,
        expected_dataset: str,
        device: str | torch.device,
    ) -> None:
        self.path = Path(path).resolve()
        payload = torch.load(self.path, map_location="cpu", weights_only=False)
        if payload.get("schema") != ASSET_SCHEMA:
            raise RuntimeError("unexpected FDR asset schema in %s" % self.path)
        if payload.get("dataset") != expected_dataset:
            raise RuntimeError("FDR asset/dataset mismatch in %s" % self.path)
        if payload.get("information_boundary") != (
            "class names and pre-existing class-name-only descriptions; no target "
            "images, supports, queries, labels, or performance"
        ):
            raise RuntimeError("invalid FDR asset information boundary")
        if payload.get("reconstruction_status") != "matched_not_source_parity":
            raise RuntimeError("FDR asset must disclose matched reconstruction status")

        self.dataset = expected_dataset
        self.device = torch.device(device)
        self.payload = payload
        self.asset_sha256 = sha256_file(self.path)
        self.description_features = F.normalize(
            payload["description_features"].float(), dim=-1
        ).to(self.device)
        self.dimension = int(self.description_features.shape[1])
        self.num_classes = int(self.description_features.shape[0])
        if int(payload.get("num_classes", -1)) != self.num_classes:
            raise RuntimeError("FDR class-count mismatch")

        config = payload.get("config", {})
        required = {"top_q", "top_r", "alpha", "softmax_temperature"}
        if not required.issubset(config):
            raise RuntimeError("incomplete FDR configuration")
        self.top_q = int(config["top_q"])
        self.top_r = int(config["top_r"])
        self.alpha = float(config["alpha"])
        self.softmax_temperature = float(config["softmax_temperature"])
        if not (1 <= self.top_q <= self.dimension):
            raise RuntimeError("invalid FDR top-q")
        if self.top_r < 1 or not (0.0 <= self.alpha <= 1.0):
            raise RuntimeError("invalid FDR recomposition configuration")
        if self.softmax_temperature <= 0:
            raise RuntimeError("invalid FDR softmax temperature")

        classes = payload.get("classes", [])
        if len(classes) != self.num_classes:
            raise RuntimeError("FDR per-class asset count mismatch")
        self.class_keywords: list[tuple[tuple[str, torch.Tensor], ...]] = []
        for expected_id, record in enumerate(classes):
            if int(record.get("class_id", -1)) != expected_id:
                raise RuntimeError("FDR class ordering is not canonical")
            normalized = tuple(record.get("normalized_keywords", ()))
            masks = record.get("keyword_masks")
            if not torch.is_tensor(masks) or masks.dtype != torch.bool:
                raise RuntimeError("FDR keyword masks must be Boolean tensors")
            if masks.shape != (len(normalized), self.dimension):
                raise RuntimeError("FDR keyword-mask shape mismatch")
            self.class_keywords.append(
                tuple(
                    (keyword, masks[index].to(self.device))
                    for index, keyword in enumerate(normalized)
                )
            )
        self._knowledge_cache: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}

    def method_config(self, representation: str) -> dict:
        """Serializable disclosure copied into each result arm."""

        return {
            "display_name": "FDR",
            "training_free": True,
            "target_query_adaptation": False,
            "frozen_representation": representation,
            "implementation": (
                "released-equation/source-logic matched reconstruction; "
                "unreleased author keyword assets unavailable"
            ),
            "reconstruction_status": "matched_not_source_parity",
            "asset": str(self.path),
            "asset_sha256": self.asset_sha256,
            "description_source": self.payload.get("description_source"),
            "description_source_sha256": self.payload.get(
                "description_source_sha256"
            ),
            "official_repository_commit": self.payload.get(
                "official_repository_commit"
            ),
            "top_q": self.top_q,
            "top_r": self.top_r,
            "alpha": self.alpha,
            "softmax_temperature": self.softmax_temperature,
            "top_r_weighting": self.payload["config"].get("top_r_weighting"),
            "information_boundary": self.payload.get("information_boundary"),
        }

    def _knowledge_base(self, base_class_ids: torch.Tensor) -> Mapping[str, torch.Tensor]:
        key = tuple(sorted(int(value) for value in base_class_ids.detach().cpu()))
        cached = self._knowledge_cache.get(key)
        if cached is not None:
            return cached
        knowledge: dict[str, torch.Tensor] = {}
        for class_id in key:
            if not (0 <= class_id < self.num_classes):
                raise RuntimeError("FDR class id is outside its text asset")
            for keyword, mask in self.class_keywords[class_id]:
                if keyword in knowledge:
                    knowledge[keyword] = knowledge[keyword] | mask
                else:
                    knowledge[keyword] = mask.clone()
        self._knowledge_cache[key] = knowledge
        return knowledge

    @torch.no_grad()
    def score(
        self,
        queries: torch.Tensor,
        class_ids: torch.Tensor,
        prototypes: torch.Tensor,
        is_base: torch.Tensor,
    ) -> torch.Tensor:
        """Return higher-is-better cosine scores for one FSCIL session."""

        if queries.ndim != 2 or prototypes.ndim != 2:
            raise ValueError("FDR queries and prototypes must be matrices")
        classes, dimension = prototypes.shape
        if dimension != self.dimension or queries.shape[1] != dimension:
            raise ValueError("FDR feature dimension mismatch")
        if class_ids.shape != (classes,) or is_base.shape != (classes,):
            raise ValueError("FDR class metadata shape mismatch")
        if is_base.dtype != torch.bool or not bool(is_base.any()):
            raise ValueError("FDR requires a non-empty Boolean base-class mask")
        if int(class_ids.min()) < 0 or int(class_ids.max()) >= self.num_classes:
            raise ValueError("FDR class id is outside the asset")

        class_ids = class_ids.to(self.device).long()
        is_base = is_base.to(self.device)
        prototypes = F.normalize(prototypes.float().to(self.device), dim=-1)
        queries = F.normalize(queries.float().to(self.device), dim=-1)
        text = self.description_features[class_ids]

        base_positions = is_base.nonzero(as_tuple=False).view(-1)
        novel_positions = (~is_base).nonzero(as_tuple=False).view(-1)
        base_ids = class_ids[base_positions]
        base_prototypes = prototypes[base_positions]
        base_text = text[base_positions]
        knowledge = self._knowledge_base(base_ids)

        calibrated = prototypes.clone()
        for position_tensor in novel_positions:
            position = int(position_tensor)
            class_id = int(class_ids[position])
            novel_text = text[position]

            holistic_similarity = (
                novel_text.unsqueeze(0) @ base_text.transpose(0, 1)
            ).squeeze(0)
            holistic_weights = torch.softmax(
                holistic_similarity * self.softmax_temperature, dim=0
            )
            holistic_prior = F.normalize(
                holistic_weights.unsqueeze(0) @ base_prototypes, dim=-1
            ).squeeze(0)
            updated = (
                (1.0 - self.alpha) * prototypes[position]
                + self.alpha * holistic_prior
            )

            for keyword, _class_specific_mask in self.class_keywords[class_id]:
                mask = knowledge.get(keyword)
                if mask is None:
                    continue
                dimensions = mask.nonzero(as_tuple=False).view(-1)
                if not dimensions.numel():
                    continue
                base_segment_text = base_text[:, dimensions]
                novel_segment_text = novel_text[dimensions].unsqueeze(0)
                similarity = F.cosine_similarity(
                    novel_segment_text, base_segment_text, dim=-1
                )
                width = min(self.top_r, int(similarity.numel()))
                values, indices = torch.topk(similarity, k=width, dim=0)

                # Match the released implementation exactly: non-top-r logits
                # are zero-filled before a global softmax rather than masked to
                # negative infinity.  At the released temperatures their mass
                # is generally negligible, but recording this prevents a silent
                # paper/code ambiguity.
                filtered = torch.zeros_like(similarity)
                filtered[indices] = values
                weights = torch.softmax(
                    filtered * self.softmax_temperature, dim=0
                )
                recomposed = weights @ base_prototypes[:, dimensions]
                updated[dimensions] = (
                    (1.0 - self.alpha) * updated[dimensions]
                    + self.alpha * recomposed
                )
            calibrated[position] = updated

        calibrated = F.normalize(calibrated, dim=-1)
        scores = queries @ calibrated.transpose(0, 1)
        if scores.shape != (queries.shape[0], classes):
            raise RuntimeError("FDR produced an invalid score shape")
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError("FDR produced non-finite scores")
        return scores
