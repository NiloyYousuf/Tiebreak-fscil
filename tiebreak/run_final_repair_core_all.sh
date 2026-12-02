#!/usr/bin/env bash
set -Eeuo pipefail

RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
CODE_DIR=${RUN_ROOT}/code
trap 'status=$?; printf "status=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${RUN_ROOT}/CORE_CAMPAIGN_FAILED"; exit "${status}"' ERR

while [[ ! -f "${RUN_ROOT}/PRIMARY_COMPLETE" ]] && \
      pgrep -f '^bash ${WORK_ROOT}/tiebreak-final-proof/code/run_final_repair_primary.sh$' >/dev/null; do
  sleep 30
done
if [[ ! -f "${RUN_ROOT}/PRIMARY_COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_primary.sh"
fi
if [[ ! -f "${RUN_ROOT}/repair_ablation/COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_ablation.sh"
fi
if [[ ! -f "${RUN_ROOT}/multishot/COMPLETE" ]]; then
  bash "${CODE_DIR}/run_final_repair_multishot.sh"
fi
date --iso-8601=seconds >"${RUN_ROOT}/CORE_CAMPAIGN_COMPLETE"
trap - ERR
