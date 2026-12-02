#!/usr/bin/env bash
set -Eeuo pipefail

# Worker B's independent extended branch.  It starts as soon as workerb's multishot
# stage is complete and owns only the directories listed below.
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
SOURCE_ROOT=${BIMC_ROOT:-${RUN_ROOT}/canonical_bimc_source}
CODE_DIR=${RUN_ROOT}/code
ORCHESTRATION_DIR=${RUN_ROOT}/orchestration
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps

export BIMC_ROOT=${SOURCE_ROOT}
export TIEBREAK_REPAIR_ROOT=${RUN_ROOT}
export TIEBREAK_PYTHON=${PYTHON_BIN}
export TIEBREAK_SUPPORT_DIR=${SUPPORT_DIR}
export TIEBREAK_MULTISHOT_DIR=${RUN_ROOT}/multishot
export TIEBREAK_VARIANT=repaired
export TIEBREAK_EXPECTED_MOUNT=${WORK_ROOT}/newVolume
export TIEBREAK_EXPECTED_FSTYPE=fuseblk
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test "$(hostname)" = WORKERB-M-Lab
test -f "${RUN_ROOT}/PRIMARY_COMPLETE"
test -f "${RUN_ROOT}/CANONICAL_INPUTS_MATCH"
test -f "${RUN_ROOT}/multishot/COMPLETE"
failed_marker=${RUN_ROOT}/WORKERB_EXTENDED_BRANCH_FAILED
complete_marker=${RUN_ROOT}/WORKERB_EXTENDED_BRANCH_COMPLETE
rm -f -- "${failed_marker}" "${complete_marker}"
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${failed_marker}"; exit "${status}"' ERR
date --iso-8601=seconds >"${RUN_ROOT}/WORKERB_EXTENDED_BRANCH_STARTED"

stage_code_link() {
  local run_dir=$1
  local link_name=${2:-code_v1}
  mkdir -p "${run_dir}"
  if [[ ! -e "${run_dir}/${link_name}" ]]; then
    ln -s "${CODE_DIR}" "${run_dir}/${link_name}"
  fi
  test "$(readlink -f "${run_dir}/${link_name}")" = "$(readlink -f "${CODE_DIR}")"
}

OPERATING_ROOT=${RUN_ROOT}/operating_sensitivity
if [[ ! -f "${OPERATING_ROOT}/COMPLETE" ]]; then
  stage_code_link "${OPERATING_ROOT}"
  TIEBREAK_SENSITIVITY_DIR=${OPERATING_ROOT} \
    TIEBREAK_SENSITIVITY_CODE_DIR=${CODE_DIR} \
    bash "${CODE_DIR}/run_operating_sensitivity_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workerb_operating.log" 2>&1
  date --iso-8601=seconds >"${OPERATING_ROOT}/COMPLETE"
fi

MEMBER_ALL_ROOT=${RUN_ROOT}/prompt_members_all_datasets
if [[ ! -f "${MEMBER_ALL_ROOT}/COMPLETE" ]]; then
  stage_code_link "${MEMBER_ALL_ROOT}" code_v2
  TIEBREAK_MEMBER_ALL_DIR=${MEMBER_ALL_ROOT} \
    TIEBREAK_CANONICAL_ANALYSIS=${RUN_ROOT}/analysis/primary/analysis.json \
    TIEBREAK_SAFE_RUN_PREFIX=${RUN_ROOT} \
    bash "${CODE_DIR}/run_pair_member_bimc_ens_all_datasets_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workerb_prompt_all.log" 2>&1
fi

ORDER_ROOT=${RUN_ROOT}/novel_orders
if [[ ! -f "${ORDER_ROOT}/COMPLETE" ]]; then
  TIEBREAK_ORDER_DIR=${ORDER_ROOT} \
    bash "${ORCHESTRATION_DIR}/run_dual_worker_workerb_orders.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workerb_orders.log" 2>&1
fi

SELECTOR_ROOT=${RUN_ROOT}/selector_stability
if [[ ! -f "${SELECTOR_ROOT}/COMPLETE" ]]; then
  stage_code_link "${SELECTOR_ROOT}"
  TIEBREAK_SELECTOR_DIR=${SELECTOR_ROOT} \
    bash "${ORCHESTRATION_DIR}/run_dual_worker_workerb_selector.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workerb_selector.log" 2>&1
fi

sha256sum "${ORCHESTRATION_DIR}"/run_dual_worker_workerb_*.sh \
  >"${RUN_ROOT}/WORKERB_ORCHESTRATION_SHA256SUMS"
date --iso-8601=seconds >"${complete_marker}"
trap - ERR
rm -f -- "${failed_marker}"
