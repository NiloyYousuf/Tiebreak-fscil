#!/usr/bin/env bash
# S1 Text evidence for the RanPAC/Tip-Adapter FSCIL adaptations: per-session base/new accuracy on one base-only
# CIFAR-100 pseudo-episode, with the verbatim rules (archived tree) and with the adapted rules (code_v3).
set -euo pipefail
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
PY=${CONDA_ENV}/bin/python
D=${R}/scorers/diagnostics
mkdir -p "${D}"
export BIMC_ROOT=${BIMC_ROOT} PYTHONPYCACHEPREFIX=${R}/tmp/pycache
exec 9>"${R}/gpu.lock"; flock 9
# The script is fed on stdin from inside each tree, so Python imports that tree's extra_anchors.py
# (a script path would put code/extra_scorers first on sys.path). Each JSON records the module it loaded.
for spec in "verbatim:${R}/scorers/diag_trees/verbatim" "adapted:${R}/code_v3"; do
  label=${spec%%:*}; tree=${spec#*:}
  (cd "${tree}" && PYTHONPATH="${tree}" "${PY}" - cifar100 simpleshot,ranpac,tip_adapter \
     "${D}/cifar100_${label}.json" "${label}" < "${R}/code/extra_scorers/diagnose_scorers.py" > "${D}/cifar100_${label}.log" 2>&1)
done
"${PY}" - "${D}" <<'PY'
import json, sys
v = json.load(open(sys.argv[1] + "/cifar100_verbatim.json")); a = json.load(open(sys.argv[1] + "/cifar100_adapted.json"))
assert v["verbatim_rules"] and not a["verbatim_rules"], (v["module"], a["module"])
print("diagnostic trees verified:", v["module"], a["module"])
PY
echo DIAGNOSTICS_DONE
