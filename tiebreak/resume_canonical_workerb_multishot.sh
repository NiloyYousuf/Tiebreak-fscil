#!/usr/bin/env bash
set -Eeuo pipefail

# Recovery queue used after the cross-worker asset parity gate invalidated the
# first workerb multishot attempt.  It waits for the fresh base-only derivations
# and then runs the unchanged frozen evaluator against the canonical overlay.
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
SOURCE_ROOT=${BIMC_ROOT:-${RUN_ROOT}/canonical_bimc_source}
CODE_DIR=${RUN_ROOT}/code
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
MS_ROOT=${RUN_ROOT}/multishot
failed_marker=${RUN_ROOT}/CANONICAL_MULTISHOT_RECOVERY_FAILED
complete_marker=${RUN_ROOT}/CANONICAL_MULTISHOT_RECOVERY_COMPLETE

test "$(hostname)" = WORKERB-M-Lab
test -f "${RUN_ROOT}/CANONICAL_INPUTS_MATCH"
rm -f -- "${failed_marker}" "${complete_marker}"
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${failed_marker}"; exit "${status}"' ERR

while [[ ! -f "${MS_ROOT}/BASE_ONLY_PRECOMPUTE_COMPLETE" ]]; do
  if ! pgrep -f "precompute_final_multishot_derivations[.]sh" >/dev/null; then
    printf 'canonical precompute exited without its completion marker\n' >&2
    exit 1
  fi
  sleep 15
done

if [[ ! -f "${MS_ROOT}/COMPLETE" ]] &&
   ! pgrep -f "^bash ${CODE_DIR}/run_final_repair_multishot[.]sh$" >/dev/null; then
  BIMC_ROOT=${SOURCE_ROOT} TIEBREAK_REPAIR_ROOT=${RUN_ROOT} \
    TIEBREAK_PYTHON=${PYTHON_BIN} \
    bash "${CODE_DIR}/run_final_repair_multishot.sh" \
    >"${RUN_ROOT}/logs/canonical_multishot_launcher.log" 2>&1
fi

test -f "${MS_ROOT}/COMPLETE"
test ! -f "${MS_ROOT}/FAILED"
date --iso-8601=seconds >"${complete_marker}"
trap - ERR
rm -f -- "${failed_marker}"
