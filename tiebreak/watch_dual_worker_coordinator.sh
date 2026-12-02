#!/usr/bin/env bash
set -Eeuo pipefail

WORKSPACE=${TIEBREAK_LOCAL_WORKSPACE:-${REPO_ROOT}/selfcalib-disc-prompt}
COORDINATOR=${WORKSPACE}/paper/experiments/exact_tiebreak_suite/run_dual_worker_local_coordinator.sh
WORKERA_HOST=${TIEBREAK_WORKERA_HOST:-${WORKER_HOST}}
WORKERB_HOST=${TIEBREAK_WORKERB_HOST:-${WORKER_HOST}}
WORKERA_ROOT=${TIEBREAK_WORKERA_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
WORKERB_ROOT=${TIEBREAK_WORKERB_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
LOG=${TIEBREAK_COORDINATOR_LOG:-/tmp/tiebreak-dual-worker-coordinator.log}
FAILED=${TIEBREAK_WATCHDOG_FAILED:-/tmp/tiebreak-dual-worker-watchdog.failed}
COMPLETE=${TIEBREAK_WATCHDOG_COMPLETE:-/tmp/tiebreak-dual-worker-watchdog.complete}

rm -f -- "${FAILED}" "${COMPLETE}"
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${FAILED}"; exit "${status}"' ERR

while ! ssh -o BatchMode=yes "${WORKERA_HOST}" \
  "test -f '${WORKERA_ROOT}/DUAL_WORKER_CAMPAIGN_COMPLETE'"; do
  workera_failure=$(ssh -o BatchMode=yes "${WORKERA_HOST}" \
    "find '${WORKERA_ROOT}' -path '${WORKERA_ROOT}/archive' -prune -o -path '${WORKERA_ROOT}/tmp' -prune -o -type f -name '*FAILED*' -print -quit" || true)
  workerb_failure=$(ssh -o BatchMode=yes "${WORKERB_HOST}" \
    "find '${WORKERB_ROOT}' -path '${WORKERB_ROOT}/archive' -prune -o -path '${WORKERB_ROOT}/tmp' -prune -o -type f -name '*FAILED*' -print -quit" || true)
  if [[ -n "${workera_failure}" || -n "${workerb_failure}" ]]; then
    printf 'worker failure marker: workera=%s workerb=%s\n' \
      "${workera_failure:-none}" "${workerb_failure:-none}" >&2
    exit 1
  fi
  workerb_precompute_lost=$(ssh -o BatchMode=yes "${WORKERB_HOST}" "
    if test -f '${WORKERB_ROOT}/SELECTOR_STABLE_FROZEN' &&
       test -f '${WORKERB_ROOT}/multishot/BASE_ONLY_PRECOMPUTE_STARTED' &&
       ! test -f '${WORKERB_ROOT}/multishot/BASE_ONLY_PRECOMPUTE_COMPLETE' &&
       ! pgrep -f 'precompute_final_multishot_derivations[.]sh' >/dev/null; then
      printf '%s' '${WORKERB_ROOT}/multishot/BASE_ONLY_PRECOMPUTE_FAILED'
    fi" || true)
  if [[ -n "${workerb_precompute_lost}" ]]; then
    printf 'worker process exited without completion marker: %s\n' \
      "${workerb_precompute_lost}" >&2
    exit 1
  fi
  if ! pgrep -f '^bash (.+/)?run_dual_worker_local_coordinator[.]sh$' >/dev/null; then
    printf '%s restarting coordinator\n' "$(date --iso-8601=seconds)" >>"${LOG}"
    setsid -f env \
      TIEBREAK_WORKERA_HOST="${WORKERA_HOST}" TIEBREAK_WORKERB_HOST="${WORKERB_HOST}" \
      TIEBREAK_WORKERA_ROOT="${WORKERA_ROOT}" TIEBREAK_WORKERB_ROOT="${WORKERB_ROOT}" \
      TIEBREAK_WORKERB_SOURCE_ROOT="${TIEBREAK_WORKERB_SOURCE_ROOT:-${WORKERB_ROOT}/canonical_bimc_source}" \
      bash -c "exec bash '${COORDINATOR}' >>'${LOG}' 2>&1 </dev/null"
  fi
  sleep 30
done

date --iso-8601=seconds >"${COMPLETE}"
trap - ERR
