#!/usr/bin/env bash
# Hybrid aggregation test: run_hybrid.sh <worker: workera|workerb> <dataset>...
# Variant final_active_mean_equal_base (code_v4) on the primary protocol: primary Gemini cache, base-only
# (K, eta) per scorer and dataset from six pseudo-episodes, the 20 released five-shot manifests, for the six
# primary scorers and the four further scorers. Before any hybrid run, the worker must reproduce the primary
# study's frozen-rule derivation of cosine NCM on CIFAR-100 (K, eta and the selection trace).
# Markers: HYBRID_<worker>.STARTED / .COMPLETE / .FAILED in the worker's run directory.
set -Eeuo pipefail
WORKER=$1; shift
DATASETS=("$@")
case ${WORKER} in
  workera)  R=${WORK_ROOT}/tiebreak-provider-transfer-20261121; PY=${CONDA_ENV}/bin/python
        export BIMC_ROOT=${BIMC_ROOT} ;;
  workerb) R=${WORK_ROOT}/tiebreak-provider-transfer-20261121; PY=${R}/fscil-env/bin/python
        export BIMC_ROOT=${WORK_ROOT}/tiebreak-final-proof-worker/canonical_bimc_source ;;
  *) echo "unknown worker ${WORKER}"; exit 2 ;;
esac
CODE=${R}/code_v4
OUT=${R}/hybrid
SUP=${BIMC_ROOT}/experiments/ojcs_extensions_20260810/support_maps
VARIANT=final_active_mean_equal_base
ANCHORS=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens simpleshot fecam ranpac tip_adapter)
export TMPDIR=${R}/tmp PYTHONPYCACHEPREFIX=${R}/tmp/pycache PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p "${OUT}"/{derived,results,analysis,logs,regression}
exec 9>"${R}/gpu.lock"; flock 9
until [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge ${GPU_FREE_MB:-20000} ]]; do sleep 60; done
trap 'printf "exit=%d time=%s\n" "$?" "$(date --iso-8601=seconds)" > "${R}/HYBRID_${WORKER}.FAILED"' ERR
rm -f "${R}/HYBRID_${WORKER}.FAILED"
date --iso-8601=seconds > "${R}/HYBRID_${WORKER}.STARTED"

result_done() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if sorted(d["completed_seeds"])==sorted(d["seeds"]) and "all_pass" in d.get("integrity",{}) else 1)' "$1"; }
json_ok() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null; }

# 0. regression: the frozen rule on this worker reproduces the primary study's derivation
if [[ ! -f ${OUT}/regression/PASS ]]; then
  "${PY}" "${CODE}/derive_multiscore_compact.py" cifar100 cosine_ncm --shots 5 --episodes 6 \
    --variant repaired --out "${OUT}/regression/cifar100_cosine_ncm.json" > "${OUT}/regression/derive.log" 2>&1
  "${PY}" - "${OUT}/regression/cifar100_cosine_ncm.json" "${R}/code/hybrid/primary_cifar100_cosine_ncm.json" <<'PY'
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
strip = lambda r: {k: v for k, v in r.items() if k != "conditional_nll_diagnostic"}
assert strip(a["best"]) == strip(b["best"]), ("selected (K, eta) differs", a["best"]["K"], a["best"]["eta"], b["best"]["K"], b["best"]["eta"])
assert [strip(t) for t in a["trace"]] == [strip(t) for t in b["trace"]], "selection trace differs"
print("regression PASS on this worker: frozen-rule derivation equals the primary study")
PY
  touch "${OUT}/regression/PASS"
fi

joined=$(IFS=,; echo "${ANCHORS[*]}")
for ds in "${DATASETS[@]}"; do
  for anchor in "${ANCHORS[@]}"; do
    artifact=${OUT}/derived/${ds}_${anchor}.json
    json_ok "${artifact}" && continue
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' "${PY}" "${CODE}/derive_multiscore_compact.py" "${ds}" "${anchor}" \
      --shots 5 --episodes 6 --variant "${VARIANT}" --out "${artifact}" > "${OUT}/logs/derive_${ds}_${anchor}.log" 2>&1
  done
  result=${OUT}/results/${ds}.json
  result_done "${result}" && continue
  rm -f "${result}" "${result}.tmp"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' "${PY}" "${CODE}/run_exact_multiscore.py" "${ds}" \
    --anchors "${joined}" --seeds 1-20 --shots 5 --variant "${VARIANT}" \
    --operating-dir "${OUT}/derived" --support-map-dir "${SUP}" --out "${result}" > "${OUT}/logs/eval_${ds}.log" 2>&1
done
trap - ERR
date --iso-8601=seconds > "${R}/HYBRID_${WORKER}.COMPLETE"
