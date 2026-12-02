#!/usr/bin/env bash
set -Eeuo pipefail

RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
CODE_DIR=${RUN_ROOT}/code
ORCHESTRATION_DIR=${RUN_ROOT}/orchestration
REPORT=${RUN_ROOT}/analysis/provenance/selector_hardening_primary_audit.json
COMPLETE=${RUN_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_COMPLETE
FAILED=${RUN_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_FAILED

test "$(hostname)" = cse-System-Product-Name
test -f "${RUN_ROOT}/SELECTOR_HARDENING_FROZEN"
rm -f -- "${COMPLETE}" "${FAILED}"
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${FAILED}"; exit "${status}"' ERR

while [[ ! -f "${RUN_ROOT}/PRIMARY_COMPLETE" ]]; do
  if ! pgrep -f "^bash ${CODE_DIR}/run_final_repair_primary[.]sh$" >/dev/null; then
    printf 'hardened primary exited without completion marker\n' >&2
    exit 1
  fi
  sleep 15
done

audit_primary() {
  "${PYTHON_BIN}" "${ORCHESTRATION_DIR}/audit_selector_hardening.py" \
    --primary-derived "${RUN_ROOT}/derived/primary/k5" \
    --primary-results "${RUN_ROOT}/results/primary/k5" \
    --out "${REPORT}"
}

if audit_primary >"${RUN_ROOT}/logs/selector_hardening_primary_audit.log" 2>&1; then
  date --iso-8601=seconds >"${RUN_ROOT}/SELECTOR_HARDENING_PRIMARY_RESULTS_REUSED"
else
  archive=${RUN_ROOT}/archive/pre_selector_hardening_target_results
  mkdir -p "${archive}/results" "${archive}/analysis"
  mv "${RUN_ROOT}"/results/primary/k5/*.json "${archive}/results/"
  find "${RUN_ROOT}/analysis/primary" -maxdepth 1 -type f -exec mv -t "${archive}/analysis" -- {} +
  mv "${RUN_ROOT}/PRIMARY_COMPLETE" "${archive}/PRIMARY_COMPLETE.pre_target_rerun"
  BIMC_ROOT=${SOURCE_ROOT} TIEBREAK_REPAIR_ROOT=${RUN_ROOT} \
    TIEBREAK_PYTHON=${PYTHON_BIN} \
    bash "${CODE_DIR}/run_final_repair_primary.sh" \
    >"${RUN_ROOT}/logs/selector_hardening_primary_target_rerun.log" 2>&1
  audit_primary >"${RUN_ROOT}/logs/selector_hardening_primary_audit.log" 2>&1
  "${PYTHON_BIN}" "${ORCHESTRATION_DIR}/audit_primary_target_rerun.py" \
    --old-results "${archive}/results" \
    --new-results "${RUN_ROOT}/results/primary/k5" \
    --out "${RUN_ROOT}/analysis/provenance/selector_stable_primary_target_rerun_audit.json" \
    >"${RUN_ROOT}/logs/selector_stable_primary_target_rerun_audit.log" 2>&1
  date --iso-8601=seconds >"${RUN_ROOT}/SELECTOR_HARDENING_PRIMARY_RESULTS_RERUN"
fi

sha256sum "${REPORT}" >"${RUN_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_SHA256SUMS"
date --iso-8601=seconds >"${COMPLETE}"
trap - ERR
rm -f -- "${FAILED}"
