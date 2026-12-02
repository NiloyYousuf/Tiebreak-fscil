#!/usr/bin/env bash
# code_v5 regression on a worker: each derivation must equal its frozen counterpart in (K, eta) and the
# selection trace (the conditional-NLL diagnostic, unused by selection, is excluded). Writes v5/regression/PASS.
set -euo pipefail
WORKER=$1
case ${WORKER} in
  workera)  R=${WORK_ROOT}/tiebreak-provider-transfer-20261121; PY=${CONDA_ENV}/bin/python
        export BIMC_ROOT=${BIMC_ROOT} ;;
  workerb) R=${WORK_ROOT}/tiebreak-provider-transfer-20261121; PY=${R}/fscil-env/bin/python
        export BIMC_ROOT=${WORK_ROOT}/tiebreak-final-proof-worker/canonical_bimc_source ;;
esac
C=${R}/code_v5; O=${R}/v5/regression; REF=${R}/code/v5/ref
export TMPDIR=${R}/tmp PYTHONPYCACHEPREFIX=${R}/tmp/pycache
mkdir -p "${O}"
exec 9>"${R}/gpu.lock"; flock 9
run() { "${PY}" "${C}/derive_multiscore_compact.py" "$1" "$2" --shots 5 --episodes 6 --variant "$3" --out "${O}/$4.json" > "${O}/$4.log" 2>&1; }
run cifar100 cosine_ncm repaired frozen_cosine_ncm
run cifar100 teen final_comparative_only control_teen
run cifar100 simpleshot repaired extra_simpleshot
run cifar100 teen final_no_support_check smoke_no_support_check
"${PY}" - "${O}" "${REF}" <<'PY'
import json, sys
o, ref = sys.argv[1], sys.argv[2]
strip = lambda r: {k: v for k, v in r.items() if k != "conditional_nll_diagnostic"}
for mine, theirs in (("frozen_cosine_ncm", "primary_cifar100_cosine_ncm"), ("control_teen", "comparative_only_cifar100_teen"),
                     ("extra_simpleshot", "scorers_cifar100_simpleshot")):
    a, b = json.load(open(f"{o}/{mine}.json")), json.load(open(f"{ref}/{theirs}.json"))
    assert strip(a["best"]) == strip(b["best"]), (mine, a["best"]["K"], a["best"]["eta"], b["best"]["K"], b["best"]["eta"])
    assert [strip(t) for t in a["trace"]] == [strip(t) for t in b["trace"]], mine
    print("match:", mine)
s = json.load(open(f"{o}/smoke_no_support_check.json"))
print("no-support-check smoke: K=%d eta=%.4g" % (s["best"]["K"], s["best"]["eta"]))
PY
touch "${O}/PASS"
