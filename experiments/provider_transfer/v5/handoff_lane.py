#!/usr/bin/env python3
"""Reassign our own lane after a complete result, without stopping other jobs."""
import argparse
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "canonical", "python", "result", "tasks"]:
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--old-pid", type=int, required=True)
    ap.add_argument("--old-lane", required=True)
    ap.add_argument("--new-lane", required=True)
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    source = args.root / "code/v5/rerun_worker.py"
    spec = importlib.util.spec_from_file_location("worker", source)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    while not worker.complete(args.result):
        time.sleep(10)
    try:
        command = Path("/proc/%d/cmdline" % args.old_pid).read_bytes().replace(b"\0", b" ").decode()
        if str(source) not in command or "--lane " + args.old_lane not in command:
            raise RuntimeError("refusing to stop a process outside the declared lane")
        os.kill(args.old_pid, signal.SIGSTOP)
        tree = {}
        for line in subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True).splitlines():
            child, parent = map(int, line.split())
            tree.setdefault(parent, []).append(child)

        def children(parent):
            for child in tree.get(parent, []):
                yield from children(child)
                yield child

        for child in children(args.old_pid):
            try:
                os.kill(child, signal.SIGTERM)
            except ProcessLookupError:
                pass
        os.kill(args.old_pid, signal.SIGTERM)
        os.kill(args.old_pid, signal.SIGCONT)
    except (FileNotFoundError, ProcessLookupError):
        pass
    state = args.root / "v5/rerun_20261125" / args.old_lane
    (state / "RUNNING").unlink(missing_ok=True)
    (state / "COMPLETE").write_text("Completed result verified; remaining tasks reassigned.\n")
    (state / "HANDOFF").write_text(str(args.result) + "\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (state.parent / (args.new_lane + ".log")).open("w") as log:
        process = subprocess.Popen([str(args.python), "-u", str(source), "--root", str(args.root),
                                    "--canonical", str(args.canonical), "--tasks", str(args.tasks),
                                    "--lane", args.new_lane], env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print("Started", args.new_lane, "PID", process.pid, flush=True)


if __name__ == "__main__":
    main()
