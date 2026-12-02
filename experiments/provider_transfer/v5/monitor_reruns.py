#!/usr/bin/env python3
"""Collect verified worker outputs and rebuild the paper as complete runs arrive.

The transport module supplies SSH authentication outside the repository.
Run with: monitor_reruns.py --transport /private/path/remote.py --plan plan.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transport", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("transport", args.transport)
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    plan = json.loads(args.plan.read_text())
    paper = Path(plan["paper"])
    col = paper.parent / "experiments/provider-transfer-20261121/collected/v5"
    before = None

    def collect(item):
        host, root = item
        result = remote.run(host, "python3 " + root + "/code/v5/collect_verified.py " + root,
                            text=True, capture_output=True, timeout=90)
        if result.returncode:
            return host, None, result.stderr[-1000:]
        return host, json.loads(result.stdout), None

    while True:
        status = {"checked_utc": datetime.now(timezone.utc).isoformat(), "hosts": {}}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {host: pool.submit(collect, (host, root)) for host, root in plan["hosts"].items()}
            for host, future in futures.items():
                try:
                    _, data, error = future.result()
                    if error:
                        status["hosts"][host] = {"error": error}
                        continue
                    path = col / ("summary_" + host + ".json")
                    temporary = path.with_suffix(".json.tmp")
                    temporary.write_text(json.dumps(data, indent=1))
                    temporary.replace(path)
                    status["hosts"][host] = {"complete_files": len(data["files"]),
                                              "lanes": data["lanes"],
                                              "excluded_incomplete": data["excluded_incomplete"]}
                except Exception as error:
                    status["hosts"][host] = {"error": repr(error)}
        fingerprint = hashlib.sha256()
        verified = set()
        for path in sorted(col.glob("summary_*.json")):
            data = json.loads(path.read_text())
            fingerprint.update(json.dumps(data["files"], sort_keys=True).encode())
            verified.update(data["files"])
        completed = col / "verified_complete.json"
        completed.write_text(json.dumps(sorted(verified)))
        def synchronize_completed(item):
            host, root = item
            remote.sync(host, str(completed), root + "/v5/verified_complete.json.tmp")
            remote.run(host, "mv " + root + "/v5/verified_complete.json.tmp "
                       + root + "/v5/verified_complete.json", check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        with ThreadPoolExecutor(max_workers=4) as pool:
            syncs = {host: pool.submit(synchronize_completed, (host, root))
                     for host, root in plan["hosts"].items()}
            for host, future in syncs.items():
                try:
                    future.result()
                except Exception as error:
                    status["hosts"][host]["completion_sync_error"] = repr(error)
        fingerprint = fingerprint.hexdigest()
        if fingerprint != before:
            log = col / "rerun_paper_build.log"
            with log.open("w") as output:
                build = subprocess.run(["bash", "tools/build.sh"], cwd=paper,
                                       stdout=output, stderr=subprocess.STDOUT)
            status["paper_build_exit"] = build.returncode
            if build.returncode == 0:
                before = fingerprint
        eight = json.loads((paper / "data/eight.json").read_text())
        ds = ["cifar100", "cub200", "miniimagenet"]
        new = ["simpleshot", "fecam", "ranpac", "tip_adapter"]
        variants = ["final_comparative_only", "class_name_only", "final_mismatched_comparative"]
        settings = ["k002", "k005", "k010", "k015", "k020", "k030", "k040", "kall",
                    "e000", "e025", "e050", "e075", "e100", "e125", "e150", "e200"]
        status["ablation_cells"] = sum(sc in eight["ablations"][v][d] for v in variants for d in ds for sc in new)
        status["sensitivity_cells"] = sum(s in eight["sensitivity"][d][sc] for d in ds for sc in new for s in settings)
        status["required_ablation_cells"] = 36
        status["required_sensitivity_cells"] = 192
        status["complete"] = (status["ablation_cells"] == 36 and status["sensitivity_cells"] == 192
                              and fingerprint == before)
        path = col / "RERUN_STATUS.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=1))
        temporary.replace(path)
        print(status["checked_utc"], "ablations", status["ablation_cells"], "/36; sensitivity",
              status["sensitivity_cells"], "/192; complete", status["complete"], flush=True)
        if status["complete"]:
            for document in ["main_plos", "S1_Text"]:
                text = subprocess.check_output(["pdftotext", str(paper / (document + ".pdf")), "-"], text=True)
                assert "pending" not in text.lower(), document
            print("All requested cells collected; both PDFs contain zero pending marks.", flush=True)
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
