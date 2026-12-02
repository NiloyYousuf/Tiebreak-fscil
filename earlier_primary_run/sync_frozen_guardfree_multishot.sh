#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
ASKPASS=${REPO_ROOT}/remote_scripts/askpass_env.sh
CREDENTIAL_RECORD=${REPO_ROOT}/remote_scripts/r.sh
LOG=${REPO_ROOT}/paper/experiments/final_guardfree_multishot_sync.log
SOURCE_EXP=${BIMC_ROOT}/experiments
TARGET_EXP=${BIMC_ROOT}/experiments
RUN_NAME=tiebreak_final_guardfree_multishot_20260816
WORKERB_LOGIN_PASSWORD=$(sed -nE 's/^export .*RPASS=([^ ]+).*$/\1/p' "${CREDENTIAL_RECORD}")
test -n "${WORKERB_LOGIN_PASSWORD:?}"
test -x "${ASKPASS}"

workerb_ssh() {
  DISPLAY=:0 SSH_ASKPASS_REQUIRE=force SSH_ASKPASS="${ASKPASS}" \
    SSH_LOGIN_PASSWORD="${WORKERB_LOGIN_PASSWORD}" setsid -w ssh \
    -o ConnectTimeout=8 ${WORKER_HOST} "$@"
}

printf '[%s] waiting for workerb multishot\n' "$(date --iso-8601=seconds)" >>"${LOG}"
while ! workerb_ssh "test -f '${SOURCE_EXP}/${RUN_NAME}/COMPLETE'"; do sleep 20; done

if ssh ${WORKER_HOST} "test -f '${TARGET_EXP}/${RUN_NAME}/COMPLETE'"; then
  printf '[%s] target already complete\n' "$(date --iso-8601=seconds)" >>"${LOG}"
  exit 0
fi
ssh ${WORKER_HOST} "test ! -e '${TARGET_EXP}/${RUN_NAME}'"

workerb_ssh "test -d '${SOURCE_EXP}/${RUN_NAME}'; tar -C '${SOURCE_EXP}' -cf - '${RUN_NAME}'" | \
  ssh ${WORKER_HOST} "set -e; tar -C '${TARGET_EXP}' -xf -; \
    test -f '${TARGET_EXP}/${RUN_NAME}/COMPLETE'; \
    test \"\$(find '${TARGET_EXP}/${RUN_NAME}/derived' -type f -name '*.json' | wc -l)\" -eq 108; \
    test \"\$(find '${TARGET_EXP}/${RUN_NAME}/results' -type f -name '*.json' | wc -l)\" -eq 36; \
    test \"\$(tr -d '\\n' <'${TARGET_EXP}/${RUN_NAME}/FROZEN_VARIANT')\" = failure2_semantic_soft; \
    date --iso-8601=seconds >'${TARGET_EXP}/${RUN_NAME}/SYNCED_FROM_WORKERB'"
printf '[%s] synchronized to workera\n' "$(date --iso-8601=seconds)" >>"${LOG}"
