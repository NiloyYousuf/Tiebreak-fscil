#!/usr/bin/env bash
set -Eeuo pipefail

RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
CODE_DIR=${RUN_ROOT}/code
trap 'status=$?; printf "status=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${RUN_ROOT}/ALL_FINAL_EXPERIMENTS_FAILED"; exit "${status}"' ERR

while [[ ! -f "${RUN_ROOT}/CORE_CAMPAIGN_COMPLETE" ]] && \
      pgrep -f '^bash ${WORK_ROOT}/tiebreak-final-proof/code/run_final_repair_core_all.sh$' >/dev/null; do
  sleep 30
done
if [[ ! -f "${RUN_ROOT}/CORE_CAMPAIGN_COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_core_all.sh"
fi
if [[ ! -f "${RUN_ROOT}/EXTENDED_COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_extended.sh"
fi
date --iso-8601=seconds >"${RUN_ROOT}/ALL_FINAL_EXPERIMENTS_COMPLETE"
trap - ERR
