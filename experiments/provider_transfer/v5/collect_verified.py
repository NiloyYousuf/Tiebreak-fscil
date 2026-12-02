#!/usr/bin/env python3
"""Print only complete, integrity-checked v5 results as a compact JSON summary."""
import hashlib
import json
from pathlib import Path
import sys

from reduce_v5 import reduce_file


def main():
    root = Path(sys.argv[1])
    result = {"schema": "tiebreak-v5-summary-v1", "files": {}, "source_sha256": {},
              "excluded_incomplete": [], "lanes": {}, "selector_rejected": []}
    for pattern in ["v5/providers/*/results/*.json", "v5/shots/*/results/*.json",
                    "v5/backbones/*/results/*.json", "v5/orders/results/*.json",
                    "v5/corruption/*/*.json", "v5/sensitivity/results/*/*.json",
                    "v5/ablations/*/results/*.json", "v5/bias/results/*.json"]:
        for path in sorted(root.glob(pattern)):
            if ".interrupted-" in path.name:
                continue
            rel = str(path.relative_to(root))
            try:
                raw = path.read_bytes()
                record = json.loads(raw)
                seeds = list(range(1, 21))
                if (record.get("completed_seeds") != seeds
                        or record.get("integrity", {}).get("all_pass") is not True
                        or any([r["seed"] for r in arm["per_seed"]] != seeds
                               for arm in record["arms"].values())):
                    result["excluded_incomplete"].append(rel)
                    continue
                reduced = reduce_file(path)
                if not reduced["scorers"] or any(r["n_seeds"] != 20 for r in reduced["scorers"].values()):
                    result["excluded_incomplete"].append(rel)
                    continue
                result["files"][rel] = reduced
                result["source_sha256"][rel] = hashlib.sha256(raw).hexdigest()
            except (KeyError, ValueError, TypeError):
                result["excluded_incomplete"].append(rel)
    for path in sorted((root / "v5/rerun_20261125").glob("*")):
        if not path.is_dir():
            continue
        lane = {"done": [p.name[5:] for p in path.glob("DONE_*")],
                "failed": {p.name[7:]: p.read_text() for p in path.glob("FAILED_*")},
                "deferred": [p.name[9:] for p in path.glob("DEFERRED_*")],
                "complete": (path / "COMPLETE").is_file()}
        for name in ["RUNNING", "WAITING"]:
            if (path / name).is_file():
                lane[name.lower()] = json.loads((path / name).read_text())
        result["lanes"][path.name] = lane
    for path in sorted(root.glob("v5/shots/*/SELECTOR_REJECTED")):
        result["selector_rejected"] += path.read_text().splitlines()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
