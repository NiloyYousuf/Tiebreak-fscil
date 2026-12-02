#!/usr/bin/env bash
set -Eeuo pipefail

# Local relay for the two authenticated workers.  It waits for the authoritative
# primary run on workera, stages that immutable prerequisite to workerb, starts the
# precomputed multishot queue, and returns the completed stage to workera.  Markers
# are copied last so no consumer can observe a partial stage.
WORKERA_HOST=${TIEBREAK_WORKERA_HOST:-${WORKER_HOST}}
WORKERB_HOST=${TIEBREAK_WORKERB_HOST:-${WORKER_HOST}}
WORKERA_ROOT=${TIEBREAK_WORKERA_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
WORKERB_ROOT=${TIEBREAK_WORKERB_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
WORKERB_SOURCE_ROOT=${TIEBREAK_WORKERB_SOURCE_ROOT:-${WORKERB_ROOT}/canonical_bimc_source}
RELAY=$(mktemp -d /tmp/tiebreak-dual-worker-relay.XXXXXX)
trap 'rm -rf -- "${RELAY}"' EXIT

note() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*"
}

wait_for_remote_file() {
  local host=$1
  local path=$2
  local failure=${3:-}
  while ! ssh -o BatchMode=yes "${host}" "test -f '${path}'"; do
    if [[ -n "${failure}" ]] && ssh -o BatchMode=yes "${host}" "test -f '${failure}'"; then
      printf 'failure marker appeared: %s:%s\n' "${host}" "${failure}" >&2
      return 1
    fi
    sleep 30
  done
}

wait_for_remote_file "${WORKERA_HOST}" "${WORKERA_ROOT}/PRIMARY_COMPLETE"
if ssh -o BatchMode=yes "${WORKERA_HOST}" \
  "test -f '${WORKERA_ROOT}/SELECTOR_HARDENING_FROZEN'"; then
  wait_for_remote_file "${WORKERA_HOST}" \
    "${WORKERA_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_COMPLETE" \
    "${WORKERA_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_FAILED"
fi
note "workera primary complete; staging immutable prerequisites to workerb"

mkdir -p "${RELAY}/primary/derived/primary" \
  "${RELAY}/primary/results/primary" "${RELAY}/primary/analysis"
rsync -a "${WORKERA_HOST}:${WORKERA_ROOT}/derived/primary/k5" \
  "${RELAY}/primary/derived/primary/"
rsync -a "${WORKERA_HOST}:${WORKERA_ROOT}/results/primary/k5" \
  "${RELAY}/primary/results/primary/"
rsync -a "${WORKERA_HOST}:${WORKERA_ROOT}/analysis/primary" \
  "${RELAY}/primary/analysis/"
for name in FROZEN_REPAIR_VARIANT PRIMARY_CODE_SHA256SUMS \
  PRIMARY_DERIVATION_SHA256SUMS PRIMARY_RESULT_SHA256SUMS PRIMARY_COMPLETE; do
  rsync -a "${WORKERA_HOST}:${WORKERA_ROOT}/${name}" "${RELAY}/primary/"
done

ssh -o BatchMode=yes "${WORKERB_HOST}" \
  "mkdir -p '${WORKERB_ROOT}/derived/primary' '${WORKERB_ROOT}/results/primary' '${WORKERB_ROOT}/analysis'"
rsync -a "${RELAY}/primary/derived/primary/k5" \
  "${WORKERB_HOST}:${WORKERB_ROOT}/derived/primary/"
rsync -a "${RELAY}/primary/results/primary/k5" \
  "${WORKERB_HOST}:${WORKERB_ROOT}/results/primary/"
rsync -a "${RELAY}/primary/analysis/primary" \
  "${WORKERB_HOST}:${WORKERB_ROOT}/analysis/"
for name in FROZEN_REPAIR_VARIANT PRIMARY_CODE_SHA256SUMS \
  PRIMARY_DERIVATION_SHA256SUMS PRIMARY_RESULT_SHA256SUMS; do
  rsync -a "${RELAY}/primary/${name}" "${WORKERB_HOST}:${WORKERB_ROOT}/"
done
rsync -a "${RELAY}/primary/PRIMARY_COMPLETE" "${WORKERB_HOST}:${WORKERB_ROOT}/"

wait_for_remote_file "${WORKERB_HOST}" \
  "${WORKERB_ROOT}/multishot/BASE_ONLY_PRECOMPUTE_COMPLETE"
if ! ssh -o BatchMode=yes "${WORKERA_HOST}" \
     "test -f '${WORKERA_ROOT}/SELECTOR_STABLE_CROSS_WORKER_MATCH'" || \
   ! ssh -o BatchMode=yes "${WORKERB_HOST}" \
     "test -f '${WORKERB_ROOT}/SELECTOR_STABLE_CROSS_WORKER_MATCH'"; then
  env TIEBREAK_WORKERA_HOST="${WORKERA_HOST}" TIEBREAK_WORKERB_HOST="${WORKERB_HOST}" \
    TIEBREAK_WORKERA_ROOT="${WORKERA_ROOT}" TIEBREAK_WORKERB_ROOT="${WORKERB_ROOT}" \
    TIEBREAK_WORKERB_SOURCE_ROOT="${WORKERB_SOURCE_ROOT}" \
    bash "$(dirname "${BASH_SOURCE[0]}")/refresh_selector_stable_worker_provenance.sh"
fi
note "workerb base-only multishot precompute complete; launching multishot evaluation"

ssh -o BatchMode=yes "${WORKERB_HOST}" "set -Eeuo pipefail
  RUN='${WORKERB_ROOT}'
  test -f \"\${RUN}/CANONICAL_INPUTS_MATCH\"
  if [[ ! -f \"\${RUN}/multishot/COMPLETE\" ]] && \
     ! pgrep -f '^bash ${WORKERB_ROOT}/code/run_final_repair_multishot.sh$' >/dev/null && \
     ! pgrep -f '^bash ${WORKERB_ROOT}/orchestration/resume_canonical_workerb_multishot.sh$' >/dev/null; then
    nohup env BIMC_ROOT='${WORKERB_SOURCE_ROOT}' \
      TIEBREAK_REPAIR_ROOT=\"\${RUN}\" \
      TIEBREAK_PYTHON=${CONDA_ENV}/bin/python \
      bash \"\${RUN}/code/run_final_repair_multishot.sh\" \
      >\"\${RUN}/logs/multishot_launcher.log\" 2>&1 &
    printf '%s\\n' \"\$!\" >\"\${RUN}/MULTISHOT_PID\"
  fi"

wait_for_remote_file "${WORKERB_HOST}" "${WORKERB_ROOT}/multishot/COMPLETE"
ssh -o BatchMode=yes "${WORKERB_HOST}" \
  "test ! -f '${WORKERB_ROOT}/multishot/FAILED' && test ! -f '${WORKERB_ROOT}/MULTISHOT_FAILED'"
note "workerb multishot complete; launching its extended branch"

ssh -o BatchMode=yes "${WORKERB_HOST}" "set -Eeuo pipefail
  RUN='${WORKERB_ROOT}'
  if [[ ! -f \"\${RUN}/WORKERB_EXTENDED_BRANCH_COMPLETE\" ]] && \
     ! pgrep -f '^bash ${WORKERB_ROOT}/orchestration/run_dual_worker_workerb_extended.sh$' >/dev/null; then
    nohup env TIEBREAK_REPAIR_ROOT=\"\${RUN}\" \
      BIMC_ROOT='${WORKERB_SOURCE_ROOT}' \
      TIEBREAK_PYTHON=${CONDA_ENV}/bin/python \
      bash \"\${RUN}/orchestration/run_dual_worker_workerb_extended.sh\" \
      >\"\${RUN}/logs/dual_worker_workerb_extended_launcher.log\" 2>&1 &
    printf '%s\n' \"\$!\" >\"\${RUN}/WORKERB_EXTENDED_BRANCH_PID\"
  fi"

mkdir -p "${RELAY}/completed"
rsync -a --exclude COMPLETE "${WORKERB_HOST}:${WORKERB_ROOT}/multishot/" \
  "${RELAY}/completed/multishot/"
rsync -a "${WORKERB_HOST}:${WORKERB_ROOT}/multishot/COMPLETE" \
  "${RELAY}/completed/multishot/"
ssh -o BatchMode=yes "${WORKERA_HOST}" "mkdir -p '${WORKERA_ROOT}/multishot'"
rsync -a --exclude COMPLETE "${RELAY}/completed/multishot/" \
  "${WORKERA_HOST}:${WORKERA_ROOT}/multishot/"
rsync -a "${RELAY}/completed/multishot/COMPLETE" \
  "${WORKERA_HOST}:${WORKERA_ROOT}/multishot/"
note "workerb multishot synced marker-last to workera"

wait_for_remote_file "${WORKERA_HOST}" "${WORKERA_ROOT}/repair_ablation/COMPLETE" \
  "${WORKERA_ROOT}/WORKERA_EARLY_QUEUE_FAILED"

ssh -o BatchMode=yes "${WORKERA_HOST}" "set -Eeuo pipefail
  test -f '${WORKERA_ROOT}/PRIMARY_COMPLETE'
  test -f '${WORKERA_ROOT}/repair_ablation/COMPLETE'
  test -f '${WORKERA_ROOT}/multishot/COMPLETE'
  env TIEBREAK_REPAIR_ROOT='${WORKERA_ROOT}' \
    BIMC_ROOT=${BIMC_ROOT} \
    TIEBREAK_PYTHON=${CONDA_ENV}/bin/python \
    bash '${WORKERA_ROOT}/code/run_final_repair_core_all.sh' \
    >'${WORKERA_ROOT}/logs/core_after_dual_worker_merge.log' 2>&1
  date --iso-8601=seconds >'${WORKERA_ROOT}/WORKERB_MULTISHOT_SYNC_COMPLETE'"
note "core campaign validated on workera"

wait_for_remote_file "${WORKERA_HOST}" "${WORKERA_ROOT}/WORKERA_EARLY_QUEUE_COMPLETE" \
  "${WORKERA_ROOT}/WORKERA_EARLY_QUEUE_FAILED"
ssh -o BatchMode=yes "${WORKERA_HOST}" "set -Eeuo pipefail
  RUN='${WORKERA_ROOT}'
  if [[ ! -f \"\${RUN}/WORKERA_EXTENDED_BRANCH_COMPLETE\" ]] && \
     ! pgrep -f '^bash ${WORKERA_ROOT}/orchestration/run_dual_worker_workera_extended.sh$' >/dev/null; then
    nohup env TIEBREAK_REPAIR_ROOT=\"\${RUN}\" \
      BIMC_ROOT=${BIMC_ROOT} \
      TIEBREAK_PYTHON=${CONDA_ENV}/bin/python \
      bash \"\${RUN}/orchestration/run_dual_worker_workera_extended.sh\" \
      >\"\${RUN}/logs/dual_worker_workera_extended_launcher.log\" 2>&1 &
    printf '%s\n' \"\$!\" >\"\${RUN}/WORKERA_EXTENDED_BRANCH_PID\"
  fi"
note "workera extended branch launched"

wait_for_remote_file "${WORKERB_HOST}" "${WORKERB_ROOT}/WORKERB_EXTENDED_BRANCH_COMPLETE" \
  "${WORKERB_ROOT}/WORKERB_EXTENDED_BRANCH_FAILED"
note "workerb extended branch complete; syncing owned stages"

sync_worker_stage() {
  local stage=$1
  local stage_relay=${RELAY}/completed/${stage}
  mkdir -p "${stage_relay}"
  rsync -az --partial --exclude COMPLETE --exclude FAILED \
    --exclude code_v1 --exclude code_v2 \
    "${WORKERB_HOST}:${WORKERB_ROOT}/${stage}/" "${stage_relay}/"
  rsync -a "${WORKERB_HOST}:${WORKERB_ROOT}/${stage}/COMPLETE" "${stage_relay}/"
  ssh -o BatchMode=yes "${WORKERA_HOST}" "mkdir -p '${WORKERA_ROOT}/${stage}'"
  rsync -az --partial --exclude COMPLETE "${stage_relay}/" \
    "${WORKERA_HOST}:${WORKERA_ROOT}/${stage}/"
  rsync -a "${stage_relay}/COMPLETE" "${WORKERA_HOST}:${WORKERA_ROOT}/${stage}/"
}

sync_worker_stage operating_sensitivity
sync_worker_stage prompt_members_all_datasets
sync_worker_stage novel_orders
sync_worker_stage selector_stability
ssh -o BatchMode=yes "${WORKERA_HOST}" \
  "date --iso-8601=seconds >'${WORKERA_ROOT}/WORKERB_EXTENDED_SYNC_COMPLETE'"
note "workerb extended outputs synced marker-last to workera"

wait_for_remote_file "${WORKERA_HOST}" "${WORKERA_ROOT}/WORKERA_EXTENDED_BRANCH_COMPLETE" \
  "${WORKERA_ROOT}/WORKERA_EXTENDED_BRANCH_FAILED"
note "workera extended branch complete; running unified final validation"

ssh -o BatchMode=yes "${WORKERA_HOST}" "set -Eeuo pipefail
  test -f '${WORKERA_ROOT}/CORE_CAMPAIGN_COMPLETE'
  test -f '${WORKERA_ROOT}/WORKERA_EXTENDED_BRANCH_COMPLETE'
  test -f '${WORKERA_ROOT}/WORKERB_EXTENDED_SYNC_COMPLETE'
  env TIEBREAK_REPAIR_ROOT='${WORKERA_ROOT}' \
    BIMC_ROOT=${BIMC_ROOT} \
    TIEBREAK_PYTHON=${CONDA_ENV}/bin/python \
    bash '${WORKERA_ROOT}/code/run_final_repair_extended.sh' \
    >'${WORKERA_ROOT}/logs/dual_worker_unified_extended_validation.log' 2>&1
  date --iso-8601=seconds >'${WORKERA_ROOT}/ALL_FINAL_EXPERIMENTS_COMPLETE'
  date --iso-8601=seconds >'${WORKERA_ROOT}/DUAL_WORKER_CAMPAIGN_COMPLETE'
  for pid in \$(pgrep -f '^bash ${WORKERA_ROOT}/code/run_final_repair_(core_all|all).sh$' || true); do
    kill -CONT \"\${pid}\"
  done"
note "full dual-worker campaign complete on workera"
