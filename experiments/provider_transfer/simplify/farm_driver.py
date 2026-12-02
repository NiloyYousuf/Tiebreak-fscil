#!/usr/bin/env python3
"""Schedule and collect the base-only simplification audit across five GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import time


PROBE = '''import json,pathlib,subprocess,sys
r=pathlib.Path(sys.argv[1]);out={'files':{},'lanes':{}}
for pat in ['simplify/derived/unweighted1/*.json','simplify/results/*.json']:
 for p in r.glob(pat):
  try:out['files'][str(p.relative_to(r))]=json.loads(p.read_text())
  except (ValueError,FileNotFoundError):pass
for p in (r/'simplify/lanes').glob('*'):
 if not p.is_dir():continue
 d={'done':[q.name[5:] for q in p.glob('DONE_*')],'failed':{}}
 for q in p.glob('FAILED_*'):
  log=p/(q.name[7:]+'.log')
  d['failed'][q.name[7:]]=log.read_text(errors='replace')[-5000:] if log.exists() else q.read_text()
 for name in ['RUNNING','WAITING']:
  if (p/name).exists():
   try:d[name.lower()]=json.loads((p/name).read_text())
   except ValueError:pass
 out['lanes'][p.name]=d
out['gpu_free']=[int(s) for s in subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()]
print(json.dumps(out))
'''

STOP_OWN_QUEUES = '''import os,pathlib,signal,subprocess,sys,json
root=pathlib.Path(sys.argv[1]);script=str(root/'code/simplify/audit_queue.py');stopped=[]
for p in pathlib.Path('/proc').glob('[0-9]*'):
 try:
  argv=p.joinpath('cmdline').read_bytes().split(b'\\0')
  argv=[v.decode() for v in argv if v]
  if script not in argv or '--lane' not in argv:continue
  pid=int(p.name);lane=argv[argv.index('--lane')+1]
  os.kill(pid,signal.SIGSTOP);tree={}
  for line in subprocess.check_output(['ps','-eo','pid=,ppid='],text=True).splitlines():
   child,parent=map(int,line.split());tree.setdefault(parent,[]).append(child)
  def descendants(parent):
   for child in tree.get(parent,[]):
    yield from descendants(child)
    yield child
  for child in descendants(pid):
   try:os.kill(child,signal.SIGTERM)
   except ProcessLookupError:pass
  os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
  state=root/'simplify/lanes'/lane
  state.joinpath('CANCELLED_REMAINING').write_text('The fixed promotion gate has already failed in a completed context.\\n')
  state.joinpath('RUNNING').unlink(missing_ok=True);stopped.append(pid)
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
print(json.dumps(stopped))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transport", type=Path, required=True)
    ap.add_argument("--paper", type=Path, required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("remote", args.transport)
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    paper = args.paper.resolve()
    campaign = paper.parent / "experiments/provider-transfer-20261121"
    code = campaign / "code/simplify"
    col = campaign / "collected/simplify"
    results = col / "results"
    derived = col / "derived/unweighted1"
    results.mkdir(parents=True, exist_ok=True)
    derived.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((code / "PROTOCOL_20261125.json").read_text())
    protocol_sha = hashlib.sha256((code / "PROTOCOL_20261125.json").read_bytes()).hexdigest()
    roots = json.loads((campaign / "code/v5/rerun_plan_20261125.json").read_text())["hosts"]
    original = {"clip_zeroshot", "teen", "bimc_sgl", "bimc_ens"}
    tasks = {}
    for ds in protocol["datasets"]:
        for sc in protocol["scorers"]:
            if sc != "fecam":
                identity = "tune_" + ds + "_" + sc
                tasks[identity] = {"id": identity, "kind": "tune", "dataset": ds, "anchor": sc}
            for prefix, conditions in [("base5", [c for c in protocol["conditions"] if c != "clean1"]),
                                       ("base1", ["clean1"])]:
                if prefix == "base1" and sc == "fecam":
                    continue
                identity = prefix + "_" + ds + "_" + sc
                tasks[identity] = {"id": identity, "kind": "validate", "dataset": ds,
                                   "anchor": sc, "conditions": conditions}
    initial = {"workera0": "base5_cifar100_clip_zeroshot", "workerc0": "base5_cub200_teen",
               "workerc1": "base5_miniimagenet_bimc_sgl", "cse0": "tune_cifar100_ranpac",
               "workerb0": "tune_cifar100_clip_zeroshot"}
    if (col / "AUDIT_STATUS.json").is_file():
        previous = json.loads((col / "AUDIT_STATUS.json").read_text())
        initial.update(previous.get("running", {}))
    lanes = {}
    for lane, task in initial.items():
        host = lane[:-1]
        root = roots[host]
        python = {"workera": "${CONDA_ENV}/bin/python",
                  "workerb": root + "/fscil-env/bin/python", "cse": root + "/runtime/fscil-env/bin/python",
                  "workerc": "${HOME}/tiebreak-runtime-20261125/fscil-env/bin/python"}[host]
        canonical = {"workera": "${BIMC_ROOT}",
                     "workerb": "${WORK_ROOT}/tiebreak-final-proof-worker/canonical_bimc_source"}.get(host, root + "/canonical")
        lanes[lane] = {"host": host, "root": root, "python": python, "canonical": canonical,
                       "gpu": int(lane[-1]), "full": host in {"workerb", "cse"}, "current": task}
    previous = json.loads((col / "AUDIT_STATUS.json").read_text()) if (col / "AUDIT_STATUS.json").is_file() else {}
    complete = set()
    rejected = previous.get("selection_rejected", {})
    failures = previous.get("failures", {})
    require_full = set(previous.get("require_full", []))
    attempts = previous.get("attempts", {})
    operating = json.loads((col / "operating.json").read_text())
    operating_sha = None

    def finish_decision():
        subprocess.run(["python3", str(code / "decide.py"), "--campaign", str(campaign)], check=True)
        decision = json.loads((col / "DECISION.json").read_text())
        if not decision["promote_unweighted"] and not decision["execution_failures"]:
            subprocess.run(["python3", str(paper / "tools/derive_simplification.py"), "--publish"], cwd=paper, check=True)
            with (col / "paper_build.log").open("w") as log:
                build = subprocess.run(["bash", "tools/build.sh"], cwd=paper,
                                       stdout=log, stderr=subprocess.STDOUT)
            status = json.loads((col / "AUDIT_STATUS.json").read_text())
            status["paper_build_exit"] = build.returncode
            status["paper_updated"] = build.returncode == 0
            (col / "AUDIT_STATUS.json").write_text(json.dumps(status, indent=1))
            if build.returncode:
                raise RuntimeError("Audit paper build failed; inspect collected/simplify/paper_build.log")

    def collect(host):
        import shlex
        command = "python3 - " + shlex.quote(roots[host]) + " <<'AUDIT_PROBE'\n" + PROBE + "\nAUDIT_PROBE"
        r = remote.run(host, command, text=True, capture_output=True, timeout=60)
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
        return json.loads(r.stdout)

    def launch(lane, task):
        label = lane["host"] + str(lane["gpu"])
        local = col / ("tasks_" + label + ".json")
        local.write_text(json.dumps([task], indent=1))
        root = lane["root"]
        remote.sync(lane["host"], str(local), root + "/simplify/tasks_" + label + ".json")
        heavy = task["kind"] == "tune" or task["anchor"] not in original or task["id"] in require_full
        minimum = 14000 if heavy else 2400
        fraction = 0.85 if heavy else 0.075
        command = ("nohup env CUDA_VISIBLE_DEVICES=%d OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 " % lane["gpu"]
                   + lane["python"] + " -u " + root + "/code/simplify/audit_queue.py --root " + root
                   + " --canonical " + lane["canonical"] + " --tasks " + root + "/simplify/tasks_" + label
                   + ".json --lane " + label + " --min-free-mb " + str(minimum)
                   + " --memory-fraction " + str(fraction) + " >> " + root + "/simplify/lanes/" + label
                   + ".log 2>&1 < /dev/null & echo $!")
        r = remote.run(lane["host"], command, text=True, capture_output=True, timeout=30)
        if r.returncode:
            raise RuntimeError(r.stderr)
        lane["current"] = task["id"]
        attempts[task["id"]] = attempts.get(task["id"], 0) + 1
        print("DISPATCH", label, task["id"], "PID", r.stdout.strip(), flush=True)

    while True:
        probes = {}
        errors = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {h: pool.submit(collect, h) for h in roots}
            for host, future in futures.items():
                try:
                    probes[host] = future.result()
                except Exception as error:
                    errors[host] = repr(error)
        for host, probe in probes.items():
            for rel, record in probe["files"].items():
                if "/derived/" in rel:
                    if record.get("variant") != protocol["candidate"] or record.get("shots") != 1:
                        continue
                    assert record["episodes"] == 6 and len(record["trace"]) == 7
                    ds, sc = record["dataset"], record["anchor"]
                    cfg = record["public_config"]
                    assert cfg == {"K": record["best"]["K"], "eta": record["best"]["eta"]}
                    assert math.isfinite(cfg["eta"]) and cfg["eta"] >= 0
                    (derived / Path(rel).name).write_text(json.dumps(record, indent=1))
                    operating[protocol["candidate"]][ds][sc]["1"] = cfg
                    complete.add("tune_" + ds + "_" + sc)
                else:
                    identity = Path(rel).stem
                    assert record["protocol_sha256"] == protocol_sha
                    if record.get("complete"):
                        for condition in tasks[identity]["conditions"]:
                            x = record["conditions"][condition]
                            assert x["episodes"] == protocol["validation_episodes"]
                            assert all(len(x["per_episode"][v]) == 20 for v in record["variants"])
                        assert all(v is True for k, v in record["integrity"].items() if k not in ["target_test_rows_deleted", "future_training_rows_poisoned"])
                        (results / Path(rel).name).write_text(json.dumps(record, indent=1))
                        complete.add(identity)
                    else:
                        (results / (identity + ".partial.json")).write_text(json.dumps(record, indent=1))
        raw = (json.dumps(operating, indent=1) + "\n").encode()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != operating_sha:
            path = col / "operating.json"
            path.write_bytes(raw)
            (col / "operating_versions" / (digest + ".json")).write_bytes(raw)
            for host in roots:
                remote.sync(host, str(path), roots[host] + "/simplify/operating.json.tmp")
                remote.run(host, "mv " + roots[host] + "/simplify/operating.json.tmp "
                           + roots[host] + "/simplify/operating.json", check=True)
            operating_sha = digest
        # Rejection short-circuits a conjunction of necessary conditions;
        # it never permits promotion from an incomplete audit.
        from importlib.util import spec_from_file_location, module_from_spec
        decision_spec = spec_from_file_location("audit_decision", code / "decide.py")
        decision_module = module_from_spec(decision_spec)
        decision_spec.loader.exec_module(decision_module)
        necessary_failures = []
        have_one_shot = any(identity.startswith("base1_") for identity in complete)
        have_corruption = any(identity.startswith("base5_") for identity in complete)
        for path in results.glob("*.json"):
            if ".partial." in path.name:
                continue
            data = json.loads(path.read_text())
            for condition, record in data["conditions"].items():
                diffs = {metric: [b[metric] - a[metric] for a, b in zip(record["per_episode"][protocol["incumbent"]], record["per_episode"][protocol["candidate"]])]
                         for metric in ["avg", "novel_final", "harm_avg"]}
                reasons = []
                for metric, threshold in [("avg", -0.1), ("novel_final", -0.5), ("harm_avg", -0.25)]:
                    if sum(diffs[metric]) / 20 < threshold:
                        reasons.append(metric + " mean below " + str(threshold) + " pp")
                raw_p = decision_module.sign_noninferiority(diffs["avg"], 0.1)
                if raw_p > 0.05:
                    reasons.append("raw noninferiority p > 0.05; Holm adjustment cannot restore a pass")
                if reasons:
                    necessary_failures.append({"condition": condition, "dataset": data["dataset"],
                                               "anchor": data["anchor"], "reasons": reasons})
        stop_early = bool(have_one_shot and have_corruption and necessary_failures)
        if stop_early:
            import shlex
            for host, root in roots.items():
                command = "python3 - " + shlex.quote(root) + " <<'STOP_OWN_AUDIT'\n" + STOP_OWN_QUEUES + "\nSTOP_OWN_AUDIT"
                remote.run(host, command, text=True, capture_output=True, timeout=30)
            status = {"checked_utc": datetime.now(timezone.utc).isoformat(), "completed_jobs": len(complete),
                      "required_jobs": len(tasks), "tuned_one_shot": sum(x.startswith("tune_") for x in complete),
                      "validated_jobs": sum(x.startswith("base") for x in complete), "running": {},
                      "selection_rejected": rejected, "failures": failures, "connection_errors": errors,
                      "audit_complete": True, "stopped_early": True, "necessary_failures": necessary_failures}
            (col / "AUDIT_STATUS.json").write_text(json.dumps(status, indent=1))
            finish_decision()
            print("Stopped after a completed necessary gate failed; weighted method retained.", flush=True)
            return
        for label, lane in lanes.items():
            probe = probes.get(lane["host"])
            if not probe:
                continue
            current = lane["current"]
            state = probe["lanes"].get(label, {})
            actual = state.get("running", {}).get("id")
            if actual and actual not in complete and actual not in state.get("failed", {}):
                lane["current"] = current = actual
            if current:
                if current in complete:
                    lane["current"] = None
                elif current in state.get("failed", {}):
                    detail = state["failed"][current]
                    if tasks[current]["kind"] == "tune" and "deployment-lattice mismatch" in detail:
                        rejected[current] = detail
                        rejected["base1_" + tasks[current]["dataset"] + "_" + tasks[current]["anchor"]] = "No validated one-shot selection."
                    elif "out of memory" in detail.lower() and attempts.get(current, 0) < 3:
                        require_full.add(current)
                    else:
                        failures[current] = detail
                    lane["current"] = None
                else:
                    continue
            assigned = {l["current"] for l in lanes.values() if l["current"]}
            pending = [t for identity, t in tasks.items()
                       if identity not in complete | set(rejected) | set(failures) | assigned]
            eligible = []
            full_capacity = probe["gpu_free"][lane["gpu"]] >= 14000
            for task in pending:
                identity = task["id"]
                if not full_capacity and (task["kind"] == "tune" or task["anchor"] not in original or identity in require_full):
                    continue
                if task["kind"] != "tune" and "clean1" in task["conditions"]:
                    if "1" not in operating[protocol["candidate"]][task["dataset"]][task["anchor"]]:
                        continue
                eligible.append(task)
            minimum = 2400
            if eligible and probe["gpu_free"][lane["gpu"]] >= minimum:
                eligible.sort(key=lambda t: (0 if t["id"] == "base1_cifar100_clip_zeroshot" else 1,
                                             0 if t["kind"] == "tune" else 1,
                                             0 if t["anchor"] in {"ranpac", "tip_adapter"} else 1,
                                             t["id"]))
                launch(lane, eligible[0])
        status = {"checked_utc": datetime.now(timezone.utc).isoformat(),
                  "completed_jobs": len(complete), "required_jobs": len(tasks),
                  "tuned_one_shot": sum(x.startswith("tune_") for x in complete),
                  "validated_jobs": sum(x.startswith("base") for x in complete),
                  "running": {k: v["current"] for k, v in lanes.items()},
                  "selection_rejected": rejected, "failures": failures, "connection_errors": errors,
                  "attempts": attempts, "require_full": sorted(require_full),
                  "audit_complete": len(complete | set(rejected) | set(failures)) == len(tasks)}
        temporary = col / "AUDIT_STATUS.json.tmp"
        temporary.write_text(json.dumps(status, indent=1))
        temporary.replace(col / "AUDIT_STATUS.json")
        (col / "FARM_TASKS.json").write_text(json.dumps(tasks, indent=1))
        print(status["checked_utc"], "done", len(complete), "/", len(tasks),
              "rejected", len(rejected), "failed", len(failures), flush=True)
        if status["audit_complete"]:
            finish_decision()
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
