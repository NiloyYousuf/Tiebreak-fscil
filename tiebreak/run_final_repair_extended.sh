#!/usr/bin/env bash
set -Eeuo pipefail

SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
CODE_DIR=${RUN_ROOT}/code
SUPPORT_DIR=${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
VARIANT=repaired
MS_ROOT=${RUN_ROOT}/multishot

export BIMC_ROOT=${SOURCE_ROOT}
export TIEBREAK_REPAIR_ROOT=${RUN_ROOT}
export TIEBREAK_PYTHON=${PYTHON_BIN}
export TIEBREAK_SUPPORT_DIR=${SUPPORT_DIR}
export TIEBREAK_MULTISHOT_DIR=${MS_ROOT}
export TIEBREAK_VARIANT=${VARIANT}
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export TORCH_HOME=${RUN_ROOT}/cache/torch
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
trap 'status=$?; printf "status=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${RUN_ROOT}/EXTENDED_FAILED"; exit "${status}"' ERR

test -f "${RUN_ROOT}/CORE_CAMPAIGN_COMPLETE"
mkdir -p "${RUN_ROOT}/extended_logs"
date --iso-8601=seconds >"${RUN_ROOT}/EXTENDED_STARTED"

stage_code_link() {
  local run_dir=$1
  local link_name=${2:-code_v1}
  mkdir -p "${run_dir}"
  if [[ ! -e "${run_dir}/${link_name}" ]]; then
    ln -s "${CODE_DIR}" "${run_dir}/${link_name}"
  fi
  test "$(readlink -f "${run_dir}/${link_name}")" = "$(readlink -f "${CODE_DIR}")"
}

if [[ ! -f "${RUN_ROOT}/reconstructions/COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_reconstructions.sh" \
    >"${RUN_ROOT}/extended_logs/reconstructions.log" 2>&1
fi

ULA_ROOT=${RUN_ROOT}/ula_transfer
if [[ ! -f "${ULA_ROOT}/COMPLETE" ]]; then
  stage_code_link "${ULA_ROOT}"
  TIEBREAK_ULA_DIR=${ULA_ROOT} TIEBREAK_ULA_CODE_DIR=${CODE_DIR} \
    bash "${CODE_DIR}/run_ula_transfer_queue.sh" \
    >"${RUN_ROOT}/extended_logs/ula_transfer.log" 2>&1
fi

"${PYTHON_BIN}" "${CODE_DIR}/audit_primary_multiplicity.py" \
  --direct-dir "${RUN_ROOT}/results/primary/k5" \
  --fdr-dir "${RUN_ROOT}/reconstructions/results/k5" \
  --hycal-dir "${RUN_ROOT}/reconstructions/results/k5" \
  --out "${RUN_ROOT}/analysis/primary/multiplicity.json" \
  >"${RUN_ROOT}/extended_logs/multiplicity.log" 2>&1

mkdir -p "${RUN_ROOT}/analysis/failures"
"${PYTHON_BIN}" "${CODE_DIR}/analyze_rich_failures.py" \
  --input-dir "${RUN_ROOT}/results/primary/k5" \
  --out "${RUN_ROOT}/analysis/failures/analysis.json" \
  --markdown "${RUN_ROOT}/analysis/failures/RESULTS.md" \
  >"${RUN_ROOT}/extended_logs/failure_analysis.log" 2>&1

CAL_ROOT=${RUN_ROOT}/calibration
if [[ ! -f "${CAL_ROOT}/COMPLETE" ]]; then
  stage_code_link "${CAL_ROOT}"
  TIEBREAK_CALIBRATION_DIR=${CAL_ROOT} \
    bash "${CODE_DIR}/run_calibration_multiscore_queue.sh" \
    >"${RUN_ROOT}/extended_logs/calibration.log" 2>&1
  date --iso-8601=seconds >"${CAL_ROOT}/COMPLETE"
fi

RUNTIME_ROOT=${RUN_ROOT}/runtime_invariance
if [[ ! -f "${RUNTIME_ROOT}/COMPLETE" ]]; then
  stage_code_link "${RUNTIME_ROOT}"
  TIEBREAK_RUNTIME_DIR=${RUNTIME_ROOT} TIEBREAK_RUNTIME_CODE_DIR=${CODE_DIR} \
    bash "${CODE_DIR}/run_runtime_invariance_queue.sh" \
    >"${RUN_ROOT}/extended_logs/runtime.log" 2>&1
  date --iso-8601=seconds >"${RUNTIME_ROOT}/COMPLETE"
fi

CORRUPTION_ROOT=${RUN_ROOT}/support_corruption
if [[ ! -f "${CORRUPTION_ROOT}/COMPLETE" ]]; then
  stage_code_link "${CORRUPTION_ROOT}"
  TIEBREAK_CORRUPTION_DIR=${CORRUPTION_ROOT} \
    bash "${CODE_DIR}/run_support_corruption_queue.sh" \
    >"${RUN_ROOT}/extended_logs/corruption.log" 2>&1
  date --iso-8601=seconds >"${CORRUPTION_ROOT}/COMPLETE"
fi

ORDER_ROOT=${RUN_ROOT}/novel_orders
if [[ ! -f "${ORDER_ROOT}/COMPLETE" ]]; then
  stage_code_link "${ORDER_ROOT}"
  TIEBREAK_ORDER_DIR=${ORDER_ROOT} \
    bash "${CODE_DIR}/run_novel_order_queue.sh" \
    >"${RUN_ROOT}/extended_logs/orders.log" 2>&1
  date --iso-8601=seconds >"${ORDER_ROOT}/COMPLETE"
fi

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
    >"${RUN_ROOT}/extended_logs/backbones.log" 2>&1
  date --iso-8601=seconds >"${BACKBONE_ROOT}/COMPLETE"
fi

MEMBER_ROOT=${RUN_ROOT}/prompt_members_mini
if [[ ! -f "${MEMBER_ROOT}/COMPLETE" ]]; then
  stage_code_link "${MEMBER_ROOT}"
  TIEBREAK_MEMBER_DIR=${MEMBER_ROOT} TIEBREAK_BACKBONE_DIR=${BACKBONE_ROOT} \
    bash "${CODE_DIR}/run_pair_member_multiscore_queue.sh" \
    >"${RUN_ROOT}/extended_logs/prompt_members.log" 2>&1
  date --iso-8601=seconds >"${MEMBER_ROOT}/COMPLETE"
fi

MEMBER_ALL_ROOT=${RUN_ROOT}/prompt_members_all_datasets
if [[ ! -f "${MEMBER_ALL_ROOT}/COMPLETE" ]]; then
  stage_code_link "${MEMBER_ALL_ROOT}" code_v2
  TIEBREAK_MEMBER_ALL_DIR=${MEMBER_ALL_ROOT} \
    TIEBREAK_CANONICAL_ANALYSIS=${RUN_ROOT}/analysis/primary/analysis.json \
    TIEBREAK_EXPECTED_MOUNT=${WORK_ROOT}/data \
    TIEBREAK_SAFE_RUN_PREFIX=${RUN_ROOT} \
    bash "${CODE_DIR}/run_pair_member_bimc_ens_all_datasets_queue.sh" \
    >"${RUN_ROOT}/extended_logs/prompt_members_all.log" 2>&1
fi

SENSITIVITY_ROOT=${RUN_ROOT}/operating_sensitivity
if [[ ! -f "${SENSITIVITY_ROOT}/COMPLETE" ]]; then
  stage_code_link "${SENSITIVITY_ROOT}"
  TIEBREAK_SENSITIVITY_DIR=${SENSITIVITY_ROOT} \
    TIEBREAK_SENSITIVITY_CODE_DIR=${CODE_DIR} \
    TIEBREAK_EXPECTED_MOUNT=${WORK_ROOT}/data TIEBREAK_EXPECTED_FSTYPE=ext4 \
    bash "${CODE_DIR}/run_operating_sensitivity_queue.sh" \
    >"${RUN_ROOT}/extended_logs/operating_sensitivity.log" 2>&1
  date --iso-8601=seconds >"${SENSITIVITY_ROOT}/COMPLETE"
fi

SELECTOR_ROOT=${RUN_ROOT}/selector_stability
if [[ ! -f "${SELECTOR_ROOT}/COMPLETE" ]]; then
  stage_code_link "${SELECTOR_ROOT}"
  TIEBREAK_SELECTOR_DIR=${SELECTOR_ROOT} \
    bash "${CODE_DIR}/run_selector_stability_queue.sh" \
    >"${RUN_ROOT}/extended_logs/selector_stability.log" 2>&1
  date --iso-8601=seconds >"${SELECTOR_ROOT}/COMPLETE"
fi

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_ROOT}/EXTENDED_CODE_SHA256SUMS"
date --iso-8601=seconds >"${RUN_ROOT}/EXTENDED_COMPLETE"
trap - ERR
