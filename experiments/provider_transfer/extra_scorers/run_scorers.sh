#!/usr/bin/env bash
# Four further training-free scorers (SimpleShot, FeCAM, RanPAC, Tip-Adapter) with Arbiter, on WORKERA.
# Same protocol as the primary study: the primary Gemini pair cache, base-only (K, eta) per scorer and
# dataset from six pseudo-episodes, the 20 released five-shot manifests, the frozen stable-ties-v2
# method (code_v3 = code_v2 + scorer dispatch, see make_code_v3.py).
#   0. regression: code_v3 must reproduce a code_v2 derivation and evaluation of cosine NCM exactly;
#   1. derivation per scorer and dataset; 2. evaluation; 3. analysis.
# Waits for gpu.lock and for at least ${GPU_FREE_MB:-22000} MiB of free GPU memory (the GPU is shared).
# Markers: SCORERS.STARTED / .COMPLETE / .FAILED in the run directory.
set -Eeuo pipefail
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
PY=${CONDA_ENV}/bin/python
CODE=${R}/code_v3
OUT=${R}/scorers
SUP=${BIMC_ROOT}/experiments/ojcs_extensions_20260810/support_maps
EXTRA=(simpleshot fecam ranpac tip_adapter)
DATASETS=(cifar100 miniimagenet cub200)
export BIMC_ROOT=${BIMC_ROOT} TMPDIR=${R}/tmp PYTHONPYCACHEPREFIX=${R}/tmp/pycache
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p "${OUT}"/{derived,results,analysis,logs,regression}
exec 9>"${R}/gpu.lock"
flock 9
until [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge ${GPU_FREE_MB:-22000} ]]; do sleep 60; done
trap 'printf "exit=%d time=%s\n" "$?" "$(date --iso-8601=seconds)" > "${R}/SCORERS.FAILED"' ERR
rm -f "${R}/SCORERS.FAILED"
date --iso-8601=seconds > "${R}/SCORERS.STARTED"

result_done() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if sorted(d["completed_seeds"])==sorted(d["seeds"]) and "all_pass" in d.get("integrity",{}) else 1)' "$1"; }
json_ok() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null; }

# 0. regression against the code_v2 gemini-reencode arm (same cache, scorer, dataset)
REG=${OUT}/regression
if [[ ! -f ${REG}/PASS ]]; then
  cache=${R}/caches/gemini-reencode/cifar100_pair_proto_vitb16.pt
  "${PY}" "${CODE}/derive_multiscore_compact.py" cifar100 cosine_ncm --shots 5 --episodes 6 \
    --variant repaired --pair-cache "${cache}" --out "${REG}/derived/cifar100_cosine_ncm.json" \
    > "${REG}/derive.log" 2>&1
  "${PY}" "${CODE}/run_exact_multiscore.py" cifar100 --anchors cosine_ncm --seeds 1-20 --shots 5 \
    --variant repaired --operating-dir "${REG}/derived" --support-map-dir "${SUP}" \
    --pair-cache "${cache}" --out "${REG}/cifar100.json" > "${REG}/eval.log" 2>&1
  "${PY}" - "${REG}" "${R}" <<'PY'
import json, sys
reg, run = sys.argv[1], sys.argv[2]
a = json.load(open(f"{reg}/derived/cifar100_cosine_ncm.json"))
b = json.load(open(f"{run}/derived/gemini-reencode/k5/cifar100_cosine_ncm.json"))
# The conditional-NLL entry is a reported diagnostic, not used for selection; it varies at ~1e-4 relative
# between identical GPU runs (summation order). Everything that decides K, eta and the results must match.
strip = lambda r: {k: v for k, v in r.items() if k != "conditional_nll_diagnostic"}
assert strip(a["best"]) == strip(b["best"]), "selected (K, eta) or selection accuracy differs from code_v2"
assert [strip(t) for t in a["trace"]] == [strip(t) for t in b["trace"]], "selection trace differs from code_v2"
x = json.load(open(f"{reg}/cifar100.json"))["arms"]
y = json.load(open(f"{run}/results/gemini-reencode/k5/cifar100.json"))["arms"]
for arm in ("anchor_cosine_ncm", "tiebreak_cosine_ncm"):
    assert x[arm]["per_seed"] == y[arm]["per_seed"], f"{arm} per-seed results differ from code_v2"
print("regression PASS: code_v3 reproduces code_v2 for cosine NCM on CIFAR-100 (derivation and 20 seeds)")
PY
  touch "${REG}/PASS"
fi

# 1-2. derivation and evaluation on the primary Gemini cache (no --pair-cache, as in the primary study)
joined=$(IFS=,; echo "${EXTRA[*]}")
for ds in "${DATASETS[@]}"; do
  for anchor in "${EXTRA[@]}"; do
    artifact=${OUT}/derived/${ds}_${anchor}.json
    json_ok "${artifact}" && continue
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' "${PY}" "${CODE}/derive_multiscore_compact.py" "${ds}" "${anchor}" \
      --shots 5 --episodes 6 --variant repaired --out "${artifact}" \
      > "${OUT}/logs/derive_${ds}_${anchor}.log" 2>&1
  done
  result=${OUT}/results/${ds}.json
  result_done "${result}" && continue
  rm -f "${result}" "${result}.tmp"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' "${PY}" "${CODE}/run_exact_multiscore.py" "${ds}" \
    --anchors "${joined}" --seeds 1-20 --shots 5 --variant repaired \
    --operating-dir "${OUT}/derived" --support-map-dir "${SUP}" --out "${result}" \
    > "${OUT}/logs/eval_${ds}.log" 2>&1
done

# 3. analysis
"${PY}" "${CODE}/analyze_exact_multiscore.py" --input-dir "${OUT}/results" --anchors "${joined}" \
  --out "${OUT}/analysis/analysis.json" --markdown "${OUT}/analysis/RESULTS.md" > "${OUT}/logs/analysis.log" 2>&1
trap - ERR
date --iso-8601=seconds > "${R}/SCORERS.COMPLETE"
