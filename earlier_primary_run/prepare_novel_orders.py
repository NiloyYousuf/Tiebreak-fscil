#!/usr/bin/env python3
"""Hash-freeze ten novel-class arrival permutations plus canonical order."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")


def deterministic_orders(dataset: str, canonical: list[int], alternatives: int):
    seen = {tuple(canonical)}
    output = [list(canonical)]
    trial = 0
    while len(output) < alternatives + 1:
        digest = hashlib.sha256(
            ("venue-tiebreak/%s/novel-order/%d" % (dataset, trial)).encode()
        ).digest()
        candidate = list(canonical)
        random.Random(int.from_bytes(digest[:8], "big")).shuffle(candidate)
        trial += 1
        if tuple(candidate) in seen:
            continue
        seen.add(tuple(candidate))
        output.append(candidate)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--support-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--alternatives", type=int, default=10)
    args = parser.parse_args()
    support = Path(args.support_dir)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    campaign = []
    for dataset in DATASETS:
        seed_one = json.loads(
            (support / ("support_%s_k5_seed1.json" % dataset)).read_text()
        )
        tasks = sorted(seed_one["task_novel_classes"], key=int)
        widths = [len(seed_one["task_novel_classes"][task]) for task in tasks]
        canonical = [
            int(class_id)
            for task in tasks
            for class_id in seed_one["task_novel_classes"][task]
        ]
        for order_id, order in enumerate(
            deterministic_orders(dataset, canonical, args.alternatives)
        ):
            text = ",".join(map(str, order))
            order_sha = hashlib.sha256(text.encode()).hexdigest()
            record = {
                "schema": "tiebreak_novel-order-v1",
                "dataset": dataset,
                "order_id": order_id,
                "canonical": order_id == 0,
                "novel_order_original_class_ids": order,
                "session_widths": widths,
                "order_sha256": order_sha,
                "information_boundary": "class identities and verified support manifests only; no target score or accuracy",
            }
            path = output / ("%s_order%02d.json" % (dataset, order_id))
            path.write_text(json.dumps(record, indent=1) + "\n")
            campaign.append({**record, "path": str(path.resolve())})
    summary = {
        "schema": "tiebreak_novel-order-campaign-v1",
        "alternatives_plus_canonical": args.alternatives + 1,
        "campaign": campaign,
        "target_accuracy_opened": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("froze %d dataset/order cells" % len(campaign))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
