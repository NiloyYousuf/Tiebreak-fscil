#!/usr/bin/env bash
set -Eeuo pipefail

# Queue the frozen TIEBREAK decision behind an already-running FSCIL process.
# This launcher never sends a signal to another process.  It also waits for
# every CUDA compute process to leave naturally before starting TIEBREAK.

if [[ $# -ne 2 ]]; then
  printf 'usage: %s WAIT_PID EXPECTED_COMMAND_SUBSTRING\n' "$0" >&2
  exit 2
fi

WAIT_PID=$1
EXPECTED_COMMAND=$2
SOURCE_ROOT=${TIEBREAK_SOURCE_ROOT:-${BIMC_ROOT}/experiments/tiebreak_upgrade_source_20260813}
BIMC_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
UPGRADE_RUN=${TIEBREAK_UPGRADE_DIR:-${BIMC_ROOT}/experiments/tiebreak_upgrade_20260813}
ULA_RUN=${TIEBREAK_ULA_DIR:-${BIMC_ROOT}/experiments/tiebreak_ula_transfer_20260813}
LEGACY_SOURCE=${TIEBREAK_LEGACY_SOURCE_DIR:-${SOURCE_ROOT}/legacy}
CURRENT_SOURCE=${SOURCE_ROOT}/current
STATUS_FILE=${SOURCE_ROOT}/PENDING_STATUS
LOCK_FILE=${SOURCE_ROOT}/PENDING_QUEUE.lock

[[ ${WAIT_PID} =~ ^[1-9][0-9]*$ ]]
[[ -n ${EXPECTED_COMMAND} ]]
[[ "$(findmnt -n -o TARGET -T "${BIMC_ROOT}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${BIMC_ROOT}")" == ext4 ]]
test -x "${PYTHON_BIN}"
test -s "${CURRENT_SOURCE}/run_tiebreak_upgrade_queue.sh"
test -s "${CURRENT_SOURCE}/run_ula_transfer_queue.sh"
test -d "${LEGACY_SOURCE}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  printf '%s another pending-TIEBREAK launcher owns the lock\n' \
    "$(date --iso-8601=seconds)" >&2
  exit 3
fi

write_status() {
  local state=$1
  printf '%s state=%s wait_pid=%s\n' \
    "$(date --iso-8601=seconds)" "${state}" "${WAIT_PID}" >"${STATUS_FILE}"
}

on_error() {
  local status=$?
  printf '%s state=failed exit=%d wait_pid=%s\n' \
    "$(date --iso-8601=seconds)" "${status}" "${WAIT_PID}" >"${STATUS_FILE}"
  exit "${status}"
}
trap on_error ERR

write_status waiting_for_existing_fscil
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  command_line=$(ps -p "${WAIT_PID}" -o args= || true)
  if [[ ${command_line} != *"${EXPECTED_COMMAND}"* ]]; then
    break
  fi
  sleep 30
done

write_status waiting_for_free_gpu
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; do
  sleep 30
done

write_status running_tiebreak_upgrade
env \
  BIMC_ROOT="${BIMC_ROOT}" \
  TIEBREAK_PYTHON="${PYTHON_BIN}" \
  TIEBREAK_LEGACY_SOURCE_DIR="${LEGACY_SOURCE}" \
  TIEBREAK_UPGRADE_DIR="${UPGRADE_RUN}" \
  bash "${CURRENT_SOURCE}/run_tiebreak_upgrade_queue.sh"

final_variant=$("${PYTHON_BIN}" - "${UPGRADE_RUN}/FINAL_METHOD.json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
record = json.loads(path.read_text())
if (
    record.get("schema") != "tiebreak_final-method-decision-v1"
    or record.get("decision_complete") is not True
):
    raise SystemExit("invalid final-method decision")
print(record["final_variant"])
PY
)

if [[ ${final_variant} == canonical ]]; then
  write_status running_ula_transfer
  env \
    BIMC_ROOT="${BIMC_ROOT}" \
    TIEBREAK_PYTHON="${PYTHON_BIN}" \
    TIEBREAK_LEGACY_SOURCE_DIR="${LEGACY_SOURCE}" \
    TIEBREAK_FINAL_METHOD_DECISION="${UPGRADE_RUN}/FINAL_METHOD.json" \
    TIEBREAK_ULA_DIR="${ULA_RUN}" \
    bash "${CURRENT_SOURCE}/run_ula_transfer_queue.sh"
  write_status complete_canonical_and_ula
else
  printf '%s\n' "${final_variant}" >"${SOURCE_ROOT}/ULA_PORT_REQUIRED"
  write_status complete_upgrade_ula_port_required
fi

trap - ERR
