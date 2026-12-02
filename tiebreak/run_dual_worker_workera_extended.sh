#!/usr/bin/env bash
set -Eeuo pipefail

# Worker A's independent extended branch.  Representation and prompt-subset studies
# can start after the primary/early queues; stages that consume multishot
# artifacts wait for the merged core campaign below.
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
export TIEBREAK_MULTISHOT_DIR=${RUN_ROOT}/multishot
export TIEBREAK_VARIANT=repaired
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test "$(hostname)" = cse-System-Product-Name
test -f "${RUN_ROOT}/PRIMARY_COMPLETE"
test -f "${RUN_ROOT}/WORKERA_EARLY_QUEUE_COMPLETE"
failed_marker=${RUN_ROOT}/WORKERA_EXTENDED_BRANCH_FAILED
complete_marker=${RUN_ROOT}/WORKERA_EXTENDED_BRANCH_COMPLETE
rm -f -- "${failed_marker}" "${complete_marker}"
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${failed_marker}"; exit "${status}"' ERR
date --iso-8601=seconds >"${RUN_ROOT}/WORKERA_EXTENDED_BRANCH_STARTED"

stage_code_link() {
  local run_dir=$1
  local link_name=${2:-code_v1}
  mkdir -p "${run_dir}"
  if [[ ! -e "${run_dir}/${link_name}" ]]; then
    ln -s "${CODE_DIR}" "${run_dir}/${link_name}"
  fi
  test "$(readlink -f "${run_dir}/${link_name}")" = "$(readlink -f "${CODE_DIR}")"
}

# These stages do not read the multishot branch, so overlap them with workerb's
# multishot evaluation instead of leaving workera idle.
BACKBONE_ROOT=${RUN_ROOT}/backbones
if [[ ! -f "${BACKBONE_ROOT}/COMPLETE" ]]; then
  stage_code_link "${BACKBONE_ROOT}"
  mkdir -p "${BACKBONE_ROOT}/bundles"
  OLD_BACKBONE=${SOURCE_ROOT}/experiments/tiebreak_backbones_all_datasets_20260812_final_guardfree_20260816/bundles
  for tag in rn101 vitb16 vitb32 vitl14; do
    for extension in pt json; do
      if [[ ! -e "${BACKBONE_ROOT}/bundles/${tag}.${extension}" ]]; then
        ln -s "${OLD_BACKBONE}/${tag}.${extension}" \
          "${BACKBONE_ROOT}/bundles/${tag}.${extension}"
      fi
    done
  done
  TIEBREAK_BACKBONE_DIR=${BACKBONE_ROOT} \
    bash "${CODE_DIR}/run_backbone_multiscore_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workera_backbones.log" 2>&1
  date --iso-8601=seconds >"${BACKBONE_ROOT}/COMPLETE"
fi

MEMBER_ROOT=${RUN_ROOT}/prompt_members_mini
if [[ ! -f "${MEMBER_ROOT}/COMPLETE" ]]; then
  stage_code_link "${MEMBER_ROOT}"
  TIEBREAK_MEMBER_DIR=${MEMBER_ROOT} TIEBREAK_BACKBONE_DIR=${BACKBONE_ROOT} \
    bash "${CODE_DIR}/run_pair_member_multiscore_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workera_prompt_mini.log" 2>&1
  date --iso-8601=seconds >"${MEMBER_ROOT}/COMPLETE"
fi

while [[ ! -f "${RUN_ROOT}/CORE_CAMPAIGN_COMPLETE" ]]; do
  sleep 30
done

CAL_ROOT=${RUN_ROOT}/calibration
if [[ ! -f "${CAL_ROOT}/COMPLETE" ]]; then
  stage_code_link "${CAL_ROOT}"
  TIEBREAK_CALIBRATION_DIR=${CAL_ROOT} \
    bash "${CODE_DIR}/run_calibration_multiscore_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workera_calibration.log" 2>&1
  date --iso-8601=seconds >"${CAL_ROOT}/COMPLETE"
fi

RUNTIME_ROOT=${RUN_ROOT}/runtime_invariance
if [[ ! -f "${RUNTIME_ROOT}/COMPLETE" ]]; then
  stage_code_link "${RUNTIME_ROOT}"
  TIEBREAK_RUNTIME_DIR=${RUNTIME_ROOT} \
    TIEBREAK_RUNTIME_CODE_DIR=${CODE_DIR} \
    bash "${CODE_DIR}/run_runtime_invariance_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workera_runtime.log" 2>&1
  date --iso-8601=seconds >"${RUNTIME_ROOT}/COMPLETE"
fi

CORRUPTION_ROOT=${RUN_ROOT}/support_corruption
if [[ ! -f "${CORRUPTION_ROOT}/COMPLETE" ]]; then
  stage_code_link "${CORRUPTION_ROOT}"
  TIEBREAK_CORRUPTION_DIR=${CORRUPTION_ROOT} \
    bash "${CODE_DIR}/run_support_corruption_queue.sh" \
    >"${RUN_ROOT}/logs/dual_worker_workera_corruption.log" 2>&1
  date --iso-8601=seconds >"${CORRUPTION_ROOT}/COMPLETE"
fi

sha256sum "${ORCHESTRATION_DIR}"/run_dual_worker_workera_*.sh \
  >"${RUN_ROOT}/WORKERA_ORCHESTRATION_SHA256SUMS"
date --iso-8601=seconds >"${complete_marker}"
trap - ERR
rm -f -- "${failed_marker}"
