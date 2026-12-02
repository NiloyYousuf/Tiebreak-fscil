#!/usr/bin/env bash
set -Eeuo pipefail

# Worker-A-side half of the two-GPU final campaign.  The ordinary core/all
# orchestrators remain paused while this queue runs, preventing duplicate
# result writers.  The workerb worker independently owns multishot.
SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
CODE_DIR=${RUN_ROOT}/code
ORCHESTRATION_DIR=${RUN_ROOT}/orchestration
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps

export BIMC_ROOT=${SOURCE_ROOT}
export TIEBREAK_REPAIR_ROOT=${RUN_ROOT}
export TIEBREAK_PYTHON=${PYTHON_BIN}
export TIEBREAK_SUPPORT_DIR=${SUPPORT_DIR}
export TIEBREAK_VARIANT=repaired
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test "$(hostname)" = cse-System-Product-Name
trap 'status=$?; printf "status=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${RUN_ROOT}/WORKERA_EARLY_QUEUE_FAILED"; exit "${status}"' ERR
date --iso-8601=seconds >"${RUN_ROOT}/WORKERA_EARLY_QUEUE_STARTED"

while [[ ! -f "${RUN_ROOT}/PRIMARY_COMPLETE" ]] && \
      pgrep -f "^bash ${RUN_ROOT}/code/run_final_repair_primary.sh$" >/dev/null; do
  sleep 30
done
test -f "${RUN_ROOT}/PRIMARY_COMPLETE"
if [[ -f "${RUN_ROOT}/SELECTOR_STABLE_FROZEN" ]]; then
  while [[ ! -f "${RUN_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_COMPLETE" ]] && \
        pgrep -f "^bash ${ORCHESTRATION_DIR}/finalize_selector_hardened_primary[.]sh$" \
          >/dev/null; do
    sleep 15
  done
  test -f "${RUN_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_COMPLETE"
fi

if [[ ! -f "${RUN_ROOT}/repair_ablation/COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_ablation.sh" \
    >"${RUN_ROOT}/logs/dual_worker_repair_ablation.log" 2>&1
fi

if [[ ! -f "${RUN_ROOT}/reconstructions/COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_reconstructions.sh" \
    >"${RUN_ROOT}/logs/dual_worker_reconstructions.log" 2>&1
fi

ULA_ROOT=${RUN_ROOT}/ula_transfer
if [[ ! -f "${ULA_ROOT}/COMPLETE" ]]; then
  mkdir -p "${ULA_ROOT}"
  if [[ ! -e "${ULA_ROOT}/code_v1" ]]; then
    ln -s "${CODE_DIR}" "${ULA_ROOT}/code_v1"
  fi
  test "$(readlink -f "${ULA_ROOT}/code_v1")" = "$(readlink -f "${CODE_DIR}")"
  TIEBREAK_ULA_DIR=${ULA_ROOT} TIEBREAK_ULA_CODE_DIR=${CODE_DIR} \
    bash "${CODE_DIR}/run_ula_transfer_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_ula_transfer.log" 2>&1
fi

"${PYTHON_BIN}" "${CODE_DIR}/audit_primary_multiplicity.py" \
  --direct-dir "${RUN_ROOT}/results/primary/k5" \
  --fdr-dir "${RUN_ROOT}/reconstructions/results/k5" \
  --hycal-dir "${RUN_ROOT}/reconstructions/results/k5" \
  --out "${RUN_ROOT}/analysis/primary/multiplicity.json" \
  >"${RUN_ROOT}/logs/dual_worker_multiplicity.log" 2>&1

mkdir -p "${RUN_ROOT}/analysis/failures"
"${PYTHON_BIN}" "${CODE_DIR}/analyze_rich_failures.py" \
  --input-dir "${RUN_ROOT}/results/primary/k5" \
  --out "${RUN_ROOT}/analysis/failures/analysis.json" \
  --markdown "${RUN_ROOT}/analysis/failures/RESULTS.md" \
  >"${RUN_ROOT}/logs/dual_worker_failure_analysis.log" 2>&1

date --iso-8601=seconds >"${RUN_ROOT}/WORKERA_EARLY_QUEUE_COMPLETE"
trap - ERR
