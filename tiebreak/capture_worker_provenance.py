#!/usr/bin/env python3
"""Capture reproducibility metadata for one final-campaign worker."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import platform
import socket
import subprocess
import sys


KEY_SOURCES = (
    "final_tiebreak.py",
    "derive_compact_exact.py",
    "variant_bridge.py",
    "run_exact_multiscore.py",
)

DATASETS = ("cifar100", "cub200", "miniimagenet")
SHOTS = (1, 3, 5, 10, 15, 20)


def canonical_input_paths(source_root: pathlib.Path) -> list[pathlib.Path]:
    """Return every cross-worker input that must be byte-identical."""

    paths: list[pathlib.Path] = []
    for dataset in DATASETS:
        paths.extend(
            (
                source_root / f"dino_feats_cls_{dataset}_clip_vitb16_R224.pt",
                source_root / f"bimc_cache_{dataset}.pt",
                source_root / "external_prompts" / f"{dataset}_pair_proto_vitb16.pt",
            )
        )
    paths.extend(
        (
            source_root
            / "external_prompts/canonical_legacy/cache/cifar100_vitl14_s076.pt",
            source_root / "external_prompts/cub200_vitl14_s076.pt",
            source_root / "external_prompts/miniimagenet_vitl14_s076.pt",
            source_root
            / "iterative-refinement/second-stage/run_unified_legacy_transfer_matrix.py",
        )
    )
    prompt_root = source_root / "external_prompts/canonical_legacy/cache"
    for dataset in DATASETS:
        paths.extend(
            (
                prompt_root / f"{dataset}_pair_members_vitb16.pt",
                prompt_root / f"{dataset}_pair_proto_vitb16.pt",
            )
        )
    support_root = source_root / "experiments/ojcs_extensions_20260810/support_maps"
    for dataset in DATASETS:
        for shots in SHOTS:
            paths.extend(
                support_root.glob(f"support_{dataset}_k{shots}_seed*.json")
            )
    paths = sorted(set(paths), key=lambda path: str(path.relative_to(source_root)))
    expected = 3 * 3 + 3 + 1 + 3 * 2 + 3 * 6 * 20
    if len(paths) != expected:
        raise RuntimeError(
            f"canonical input inventory has {len(paths)} files, expected {expected}"
        )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing canonical inputs: {missing}")
    return paths


def command(*args: str) -> str:
    completed = subprocess.run(
        args,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return completed.stdout.strip()


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def smoke_signatures(results_root: pathlib.Path) -> dict[str, str]:
    signatures = {}
    for dataset in DATASETS:
        path = results_root / f"{dataset}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("dataset") != dataset or payload.get("variant") != "repaired":
            raise RuntimeError(f"invalid cross-worker smoke result: {path}")
        integrity = payload.get("integrity", {})
        if (
            payload.get("completed_seeds") != [1]
            or integrity.get("all_pass") is not True
            or integrity.get("final_method_revision")
            != "final-repaired-isotropic-prior-stable-ties-v2"
            or integrity.get("session_zero_prediction_identity") is not True
            or integrity.get("zero_eta_prediction_identity") is not True
        ):
            raise RuntimeError(f"invalid v2 smoke integrity contract: {path}")
        arms = {}
        for arm, record in sorted(payload.get("arms", {}).items()):
            matches = [row for row in record.get("per_seed", []) if row.get("seed") == 1]
            if len(matches) != 1:
                raise RuntimeError(f"smoke result lacks exactly one seed-1 row: {path} {arm}")
            arms[arm] = {
                key: value for key, value in matches[0].items() if key != "behavior"
            }
        if len(arms) != 12:
            raise RuntimeError(f"smoke result has {len(arms)} arms, expected 12: {path}")
        encoded = json.dumps(
            arms, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        signatures[dataset] = hashlib.sha256(encoded).hexdigest()
    return signatures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", required=True, choices=("workera", "workerb"))
    parser.add_argument("--campaign-root", required=True, type=pathlib.Path)
    parser.add_argument("--source-root", required=True, type=pathlib.Path)
    parser.add_argument("--code-dir", required=True, type=pathlib.Path)
    parser.add_argument("--smoke-results", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()

    import torch

    source_mount = command(
        "findmnt", "-J", "-o", "SOURCE,TARGET,FSTYPE,OPTIONS", "-T", str(args.source_root)
    )
    gpu_rows = command(
        "nvidia-smi",
        "--query-gpu=name,uuid,driver_version,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ).splitlines()
    device = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    code_hashes = {}
    for name in KEY_SOURCES:
        path = args.code_dir / name
        if not path.is_file():
            raise RuntimeError(f"missing frozen source: {path}")
        code_hashes[name] = sha256(path)
    input_hashes = {
        str(path.relative_to(args.source_root)): sha256(path)
        for path in canonical_input_paths(args.source_root)
    }
    input_manifest = hashlib.sha256(
        "".join(f"{digest}  {name}\n" for name, digest in input_hashes.items()).encode()
    ).hexdigest()

    payload = {
        "schema": "tiebreak_final-worker-provenance-v2",
        "captured_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "worker_role": args.role,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "campaign_root": str(args.campaign_root.resolve()),
        "source_root": str(args.source_root.resolve()),
        "source_mount": json.loads(source_mount)["filesystems"],
        "python": {
            "executable": sys.executable,
            "version": sys.version,
        },
        "pytorch": {
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
        },
        "gpu": {
            "nvidia_smi_rows": gpu_rows,
            "torch_device_name": device.name if device else None,
            "torch_total_memory_bytes": device.total_memory if device else None,
            "torch_compute_capability": (
                [device.major, device.minor] if device else None
            ),
        },
        "frozen_key_source_sha256": code_hashes,
        "canonical_input_sha256": input_hashes,
        "canonical_input_manifest_sha256": input_manifest,
        "cross_worker_seed1_metric_sha256": smoke_signatures(args.smoke_results),
        "method_variant": "repaired",
        "method_revision": "final-repaired-isotropic-prior-stable-ties-v2",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
