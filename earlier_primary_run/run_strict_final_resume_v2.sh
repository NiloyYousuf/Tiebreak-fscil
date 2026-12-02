#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
EXPERIMENT_DIR=${ROOT_DIR}/experiments
SENSITIVITY_DIR=${TIEBREAK_SENSITIVITY_DIR:-${EXPERIMENT_DIR}/tiebreak_operating_sensitivity_20260811}
SELECTOR_DIR=${TIEBREAK_SELECTOR_DIR:-${EXPERIMENT_DIR}/tiebreak_selector_stability_20260811}
MEMBER_DIR=${TIEBREAK_MEMBER_DIR:-${EXPERIMENT_DIR}/tiebreak_prompt_members_20260811}
ORDER_DIR=${TIEBREAK_ORDER_DIR:-${EXPERIMENT_DIR}/tiebreak_novel_orders_20260811}
CORRUPTION_DIR=${TIEBREAK_CORRUPTION_DIR:-${EXPERIMENT_DIR}/tiebreak_support_corruption_20260811}
FAILURE_DIR=${TIEBREAK_FAILURE_DIR:-${EXPERIMENT_DIR}/tiebreak_rich_failures_20260811}
RUNTIME_DIR=${TIEBREAK_RUNTIME_DIR:-${EXPERIMENT_DIR}/tiebreak_runtime_invariance_20260811}
CALIBRATION_DIR=${TIEBREAK_CALIBRATION_DIR:-${EXPERIMENT_DIR}/tiebreak_calibration_20260811}
MASTER_LOG=${EXPERIMENT_DIR}/tiebreak_strict_final_resume_20260811.log
MASTER_COMPLETE=${EXPERIMENT_DIR}/TIEBREAK_STRICT_FINAL_COMPLETE_20260811
MASTER_FAILED=${EXPERIMENT_DIR}/TIEBREAK_STRICT_FINAL_FAILED_20260811
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
if [[ -f "${MASTER_FAILED}" ]]; then
  mv -- "${MASTER_FAILED}" "${MASTER_FAILED}.previous.$(date +%s)"
fi

on_error() {
  local status=$?
  printf '%s status=%d\n' "$(date --iso-8601=seconds)" "${status}" >"${MASTER_FAILED}"
  exit "${status}"
}
trap on_error ERR

validate_analysis() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
payload = json.loads(path.read_text())
if not payload.get("all_pass"):
    raise SystemExit("analysis did not pass: %s" % path)
PY
}

stage() {
  printf '%s stage=%s\n' "$(date --iso-8601=seconds)" "$1" | tee -a "${MASTER_LOG}"
}

stage sensitivity-analysis-v2
"${PYTHON_BIN}" "${SENSITIVITY_DIR}/code_v2/analyze_operating_sensitivity.py" \
  --run-dir "${SENSITIVITY_DIR}" \
  --out "${SENSITIVITY_DIR}/analysis/analysis.json" \
  --markdown "${SENSITIVITY_DIR}/analysis/RESULTS.md" \
  >"${SENSITIVITY_DIR}/logs/analysis_v2.log" 2>&1
validate_analysis "${SENSITIVITY_DIR}/analysis/analysis.json"
sha256sum "${SENSITIVITY_DIR}/code_v2"/*.py \
  >"${SENSITIVITY_DIR}/CODE_V2_SHA256SUMS"
sha256sum "${SENSITIVITY_DIR}"/results/*/*.json \
  "${SENSITIVITY_DIR}"/analysis/* \
  >"${SENSITIVITY_DIR}/RESULT_SHA256SUMS"
date --iso-8601=seconds >"${SENSITIVITY_DIR}/ANALYSIS_REPAIR_V2_COMPLETE"

stage selector-stability
bash "${SELECTOR_DIR}/code_v1/run_selector_stability_queue.sh"
validate_analysis "${SELECTOR_DIR}/analysis/analysis.json"
date --iso-8601=seconds >"${SELECTOR_DIR}/STRICT_FINAL_SELECTOR_COMPLETE"

stage prompt-member-sensitivity
bash "${MEMBER_DIR}/code_v1/run_pair_member_multiscore_queue.sh"
validate_analysis "${MEMBER_DIR}/analysis/analysis.json"
date --iso-8601=seconds >"${MEMBER_DIR}/STRICT_FINAL_EXTENDED_COMPLETE"

stage novel-class-orders
bash "${ORDER_DIR}/code_v1/run_novel_order_queue.sh"
validate_analysis "${ORDER_DIR}/analysis/analysis.json"
date --iso-8601=seconds >"${ORDER_DIR}/STRICT_FINAL_ORDER_COMPLETE"

stage support-corruption
bash "${CORRUPTION_DIR}/code_v1/run_support_corruption_queue.sh"
validate_analysis "${CORRUPTION_DIR}/analysis/analysis.json"
date --iso-8601=seconds >"${CORRUPTION_DIR}/STRICT_FINAL_CORRUPTION_COMPLETE"

stage rich-failure-analysis
bash "${FAILURE_DIR}/code_v1/run_rich_failure_queue.sh"
validate_analysis "${FAILURE_DIR}/analysis/analysis.json"
date --iso-8601=seconds >"${FAILURE_DIR}/STRICT_FINAL_FAILURE_ORDER_COMPLETE"

stage runtime-invariance
bash "${RUNTIME_DIR}/code_v1/run_runtime_invariance_queue.sh"
validate_analysis "${RUNTIME_DIR}/analysis/analysis.json"
date --iso-8601=seconds >"${RUNTIME_DIR}/STRICT_FINAL_RUNTIME_COMPLETE"

stage calibration
bash "${CALIBRATION_DIR}/code_v1/run_calibration_multiscore_queue.sh"
validate_analysis "${CALIBRATION_DIR}/analysis/analysis.json"
date --iso-8601=seconds >"${CALIBRATION_DIR}/STRICT_FINAL_CALIBRATION_COMPLETE"

stage complete
date --iso-8601=seconds >"${MASTER_COMPLETE}"
trap - ERR
