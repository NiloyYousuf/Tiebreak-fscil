#!/usr/bin/env python3
"""Run disjoint missing v5 study cells with the frozen evaluator and selector.

Only orchestration lives here: a task is one dataset/control or grid setting.
Complete outputs are retained; interrupted outputs are backed up before retry.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def complete(path):
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text())
        seeds = list(range(1, 21))
        return (data.get("completed_seeds") == seeds
                and data.get("integrity", {}).get("all_pass") is True
                and all([r["seed"] for r in arm["per_seed"]] == seeds
                        for arm in data["arms"].values()))
    except (KeyError, ValueError, TypeError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--canonical", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--min-free-mb", type=int, default=15000)
    ap.add_argument("--max-wait-seconds", type=int, default=0)
    args = ap.parse_args()
    root = args.root.resolve()
    code = root / "code_v5"
    v5 = root / "v5"
    state = v5 / "rerun_20261125" / args.lane
    state.mkdir(parents=True, exist_ok=True)
    os.environ.update(BIMC_ROOT=str(args.canonical), TMPDIR=str(root / "tmp"),
                      PYTHONPYCACHEPREFIX=str(root / "tmp/pycache"),
                      PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    (root / "tmp").mkdir(exist_ok=True)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    records = []

    def completed_elsewhere(result):
        path = v5 / "verified_complete.json"
        if not path.is_file():
            return False
        return str(result.relative_to(root)) in json.loads(path.read_text())

    def run(command, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as handle:
            subprocess.run([sys.executable] + list(map(str, command)),
                           stdout=handle, stderr=subprocess.STDOUT, check=True)

    for task in json.loads(args.tasks.read_text()):
        dataset = task["dataset"]
        kind = task["kind"]
        anchors = task.get("anchors", ["simpleshot", "fecam", "ranpac", "tip_adapter"])
        if kind == "ablation":
            variant = task["variant"]
            output = v5 / "ablations" / variant
            result = output / "results" / (dataset + ".json")
            operating = output / "derived"
        elif kind == "sensitivity":
            variant = "repaired"
            output = v5 / "sensitivity"
            result = output / "results" / task["setting"] / (dataset + ".json")
            operating = output / "operating" / task["setting"]
        else:
            raise ValueError("unknown task kind: " + kind)
        identity = task["id"]
        if complete(result) or completed_elsewhere(result):
            print("SKIP", identity, flush=True)
            continue
        waiting_since = time.time()
        free = -1
        while True:
            if completed_elsewhere(result):
                print("SKIP", identity, "completed on another worker", flush=True)
                break
            if args.max_wait_seconds and time.time() - waiting_since > args.max_wait_seconds:
                (state / ("DEFERRED_" + identity)).write_text("GPU memory remained occupied")
                print("DEFER", identity, "GPU memory remained occupied", flush=True)
                break
            free = int(subprocess.check_output([
                "nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
                "--format=csv,noheader,nounits"], text=True).strip())
            if free >= args.min_free_mb:
                break
            (state / "WAITING").write_text(json.dumps({"task": identity, "free_mb": free}))
            print("WAIT", identity, free, "MiB free", flush=True)
            time.sleep(30)
        if free < args.min_free_mb:
            continue
        (state / "WAITING").unlink(missing_ok=True)
        (state / "RUNNING").write_text(json.dumps(task, indent=1))
        started = time.time()
        print("START", identity, time.strftime("%Y-%m-%dT%H:%M:%S%z"), flush=True)
        try:
            if kind == "ablation":
                operating.mkdir(parents=True, exist_ok=True)
                for anchor in anchors:
                    artifact = operating / (dataset + "_" + anchor + ".json")
                    if not artifact.exists():
                        run([code / "derive_multiscore_compact.py", dataset, anchor,
                             "--shots", "5", "--episodes", "6", "--variant", variant,
                             "--out", artifact], state / (identity + "_derive_" + anchor + ".log"))
            result.parent.mkdir(parents=True, exist_ok=True)
            if result.exists():
                result.rename(result.with_suffix(".interrupted-%d.json" % time.time()))
            run([code / "run_exact_multiscore.py", dataset, "--anchors", ",".join(anchors),
                 "--shots", "5", "--variant", variant, "--operating-dir", operating,
                 "--seeds", "1-20", "--support-map-dir",
                 args.canonical / "experiments/ojcs_extensions_20260810/support_maps",
                 "--out", result], state / (identity + "_eval.log"))
            if not complete(result):
                raise RuntimeError("result failed completion/integrity gates: " + str(result))
            records.append({"task": task, "seconds": time.time() - started,
                            "result": str(result.relative_to(root)),
                            "sha256": hashlib.sha256(result.read_bytes()).hexdigest()})
            (state / ("DONE_" + identity)).write_text(json.dumps(records[-1], indent=1))
            print("DONE", identity, "seconds=%.1f" % (time.time() - started), flush=True)
        except Exception as error:
            (state / ("FAILED_" + identity)).write_text(repr(error))
            print("FAILED", identity, repr(error), flush=True)
        finally:
            (state / "RUNNING").unlink(missing_ok=True)
            (state / "records.json").write_text(json.dumps(records, indent=1))
    (state / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
