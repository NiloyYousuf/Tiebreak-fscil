#!/usr/bin/env python3
"""Run base-only simplification jobs on one GPU without touching prior runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--canonical", type=Path, required=True)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--lane", required=True)
    p.add_argument("--min-free-mb", type=int, default=14000)
    p.add_argument("--memory-fraction", type=float, default=0.85)
    args = p.parse_args()
    os.environ.update(BIMC_ROOT=str(args.canonical), TMPDIR=str(args.root / "tmp"),
                      PYTHONPYCACHEPREFIX=str(args.root / "tmp/pycache"), PYTHONNOUSERSITE="1")
    state = args.root / "simplify/lanes" / args.lane
    state.mkdir(parents=True, exist_ok=True)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    for task in json.loads(args.tasks.read_text()):
        identity, ds, sc = task["id"], task["dataset"], task["anchor"]
        if task["kind"] == "tune":
            target = args.root / "simplify/derived/unweighted1" / (ds + "_" + sc + ".json")
            command = [args.root / "code_v5/derive_multiscore_compact.py", ds, sc,
                       "--shots", "1", "--episodes", "6", "--variant", "final_no_support_check", "--out", target]
        else:
            target = args.root / "simplify/results" / (identity + ".json")
            command = [args.root / "code/simplify/base_audit.py", "--root", args.root,
                       "--canonical", args.canonical, "--dataset", ds, "--anchor", sc,
                       "--conditions", ",".join(task["conditions"]), "--out", target,
                       "--memory-fraction", str(args.memory_fraction)]
        if target.is_file():
            previous = json.loads(target.read_text())
            if previous.get("complete") or (task["kind"] == "tune" and "public_config" in previous):
                continue
        while True:
            free = int(subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
                                               "--format=csv,noheader,nounits"], text=True).strip())
            if task["kind"] != "tune" and "clean1" in task["conditions"]:
                op = json.loads((args.root / "simplify/operating.json").read_text())
                ready = "1" in op["final_no_support_check"][ds][sc]
            else:
                ready = True
            if free >= args.min_free_mb and ready:
                break
            (state / "WAITING").write_text(json.dumps({"task": identity, "free_mb": free, "operating_ready": ready}))
            time.sleep(20)
        (state / "WAITING").unlink(missing_ok=True)
        (state / "RUNNING").write_text(json.dumps(task))
        target.parent.mkdir(parents=True, exist_ok=True)
        print("START", identity, time.strftime("%Y-%m-%dT%H:%M:%S%z"), flush=True)
        try:
            with (state / (identity + ".log")).open("w") as log:
                subprocess.run([sys.executable] + list(map(str, command)), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            (state / ("DONE_" + identity)).write_text(str(target))
            print("DONE", identity, flush=True)
        except Exception as error:
            (state / ("FAILED_" + identity)).write_text(repr(error))
            print("FAILED", identity, repr(error), flush=True)
        finally:
            (state / "RUNNING").unlink(missing_ok=True)
    (state / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
