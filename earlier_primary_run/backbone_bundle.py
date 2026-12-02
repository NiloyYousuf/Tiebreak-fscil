"""Representation-complete bundle for prospective TIEBREAK backbone tests.

The canonical :class:`core.Bundle` intentionally points at the deployed
ViT-B/16 artifacts.  This loader has the same frozen-feature interface but
reads one self-contained artifact in which image features, class-name text,
generic descriptions, and comparative prompts were all encoded by the same
OpenAI CLIP backbone.  It is used only by the prospective miniImageNet
backbone ladder; it never replaces the canonical submission bundle.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from core import DEV, kappa_d


SCHEMA = "tiebreak_backbone-bundle-v1"


class BackboneBundle:
    """Expose a backbone artifact through compact TIEBREAK's bundle interface."""

    def __init__(
        self,
        path: str | Path,
        need_maps: bool = False,
        map_dir: str | Path | None = None,
        map_shots: int = 5,
        seeds=tuple(range(1, 21)),
        fill_missing_pair: bool = True,
        pair_cache: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        payload = torch.load(self.path, map_location="cpu", weights_only=False)
        if payload.get("schema") != SCHEMA:
            raise RuntimeError("unexpected backbone-bundle schema in %s" % self.path)
        if payload.get("dataset") != "miniimagenet":
            raise RuntimeError("backbone ladder is frozen to miniImageNet")
        integrity = payload.get("integrity", {})
        if not integrity.get("all_pass"):
            raise RuntimeError("failed backbone-bundle integrity gates in %s" % self.path)

        self.payload = payload
        self.ds = str(payload["dataset"])
        self.backbone = str(payload["backbone"])
        self.backbone_tag = str(payload["backbone_tag"])
        self.train_f = F.normalize(payload["train_features"].float(), dim=-1).to(DEV)
        self.test_f = F.normalize(payload["test_features"].float(), dim=-1).to(DEV)
        self.tr_y = payload["train_labels"].long().to(DEV)
        self.test_y = payload["test_labels"].long().to(DEV)
        self.d = int(self.train_f.shape[1])
        self.nb = int(payload["num_base"])
        self.ncls = int(payload["num_classes"])
        if self.train_f.shape[0] != self.tr_y.numel():
            raise RuntimeError("backbone train feature/label mismatch")
        if self.test_f.shape[0] != self.test_y.numel():
            raise RuntimeError("backbone test feature/label mismatch")

        names = F.normalize(payload["text_features"].float(), dim=-1).to(DEV)
        description_proto = F.normalize(
            payload["description_proto"].float(), dim=-1
        ).to(DEV)
        if names.shape != (self.ncls, self.d):
            raise RuntimeError("backbone class-name tensor shape mismatch")
        if description_proto.shape != (self.ncls, self.d):
            raise RuntimeError("backbone description prototype shape mismatch")
        self.text_names = names
        self.description_proto = description_proto

        pair_source = payload
        if pair_cache is not None:
            pair_path = Path(pair_cache)
            pair_source = torch.load(pair_path, map_location="cpu", weights_only=False)
            if pair_source.get("schema") != "tiebreak_pair-member-subset-v1":
                raise RuntimeError("invalid prompt-member cache %s" % pair_path)
            if Path(pair_source.get("source_bundle", "")).resolve() != self.path.resolve():
                raise RuntimeError("prompt-member cache/bundle identity mismatch")
        pair = pair_source["pair_proto"].float()
        if pair.shape != (self.ncls, self.ncls, self.d):
            raise RuntimeError("backbone comparative-prompt tensor shape mismatch")
        if fill_missing_pair:
            missing = pair.norm(dim=-1) == 0
            missing.fill_diagonal_(False)
            if bool(missing.any()):
                rows = missing.nonzero(as_tuple=False)[:, 0]
                pair[missing] = names.cpu()[rows]
        self.H_all = F.normalize(pair, dim=-1).to(DEV)
        self.pair_cache_path = (
            str(Path(pair_cache).resolve())
            if pair_cache is not None
            else str(self.path) + "::pair_proto"
        )
        self.pair_member_subset = pair_source.get("member_subset", "full_original")

        resultant = payload["desc_resultant"].float().to(DEV)
        if resultant.shape != (self.ncls,):
            raise RuntimeError("backbone description-resultant shape mismatch")
        rho_t = kappa_d(resultant, self.d)
        self.t_resultant = F.normalize(
            float(rho_t[: self.nb].mean()) * names
            + rho_t.unsqueeze(1) * description_proto,
            dim=-1,
        )
        self.lambda_t = float(payload["lambda_t"])
        self.t_inherited = F.normalize(
            (1.0 - self.lambda_t) * names
            + self.lambda_t * description_proto,
            dim=-1,
        )
        self.lambda_i = float(payload["lambda_i"])
        self.tau = float(payload["tau"])

        description_features = F.normalize(
            payload["description_features"].float(), dim=-1
        ).to(DEV)
        description_targets = payload["description_targets"].long().to(DEV)
        if description_features.shape[0] != description_targets.numel():
            raise RuntimeError("backbone description feature/target mismatch")
        self.dblocks = []
        for class_id in range(self.ncls):
            block = description_features[description_targets == class_id]
            self.dblocks.append(
                block if block.numel() else description_proto[class_id : class_id + 1]
            )

        self.base_v = F.normalize(
            torch.stack(
                [self.train_f[self.tr_y == class_id].sum(0) for class_id in range(self.nb)]
            ),
            dim=-1,
        )
        self.base_L = [
            self.train_f[self.tr_y == class_id] for class_id in range(self.nb)
        ]
        base_rows = self.train_f[self.tr_y < self.nb]
        self.S0 = torch.cov(base_rows.double().T)
        self.M0 = int(base_rows.shape[0])
        schedule = payload.get("class_index_in_task", [])
        if len(schedule) < 2:
            raise RuntimeError("backbone artifact has no incremental schedule")
        self.nsessions = len(schedule) - 1

        retained = [
            self.train_f,
            self.test_f,
            self.test_y,
            self.tr_y,
            self.H_all,
            self.text_names,
            self.description_proto,
            self.t_resultant,
            self.t_inherited,
            self.base_v,
            self.S0,
        ] + self.dblocks
        self.retained_feature_state_bytes = sum(
            int(tensor.numel() * tensor.element_size()) for tensor in retained
        )
        self.encoded_pair_tensor_bytes = int(
            self.H_all.numel() * self.H_all.element_size()
        )
        self.asset_file_bytes = {"backbone_bundle": int(self.path.stat().st_size)}

        self.maps = {}
        if need_maps:
            if map_dir is None:
                raise ValueError("backbone support maps require map_dir")
            source = Path(map_dir)
            for seed in seeds:
                support_path = source / (
                    "support_%s_k%d_seed%d.json"
                    % (self.ds, int(map_shots), int(seed))
                )
                record = json.loads(support_path.read_text())
                if (
                    record.get("dataset") != self.ds
                    or int(record.get("shots", -1)) != int(map_shots)
                    or int(record.get("seed", -1)) != int(seed)
                    or float(record.get("reconstruction_error", float("inf"))) > 1e-5
                ):
                    raise RuntimeError("invalid support map %s" % support_path)
                self.maps[int(seed)] = record

    def support(self, seed: int):
        record = self.maps[int(seed)]
        support = {
            int(class_id): torch.as_tensor(rows, device=DEV).long()
            for class_id, rows in record["support_by_class"].items()
        }
        tasks = {
            int(task): list(map(int, classes))
            for task, classes in record["task_novel_classes"].items()
        }
        return support, tasks

    def scorer_cache(self) -> dict:
        """Return the fields consumed by the frozen generic BiMC scorer."""

        keys = (
            "num_base",
            "num_classes",
            "beta",
            "lambda_i",
            "lambda_t",
            "tau",
            "ensemble_alpha",
            "gamma_base",
            "gamma_inc",
            "text_features",
            "description_proto",
            "description_features",
            "description_targets",
        )
        return {key: self.payload[key] for key in keys if key in self.payload}
