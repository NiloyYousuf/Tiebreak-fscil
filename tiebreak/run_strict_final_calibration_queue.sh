#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUNTIME_PID=${TIEBREAK_RUNTIME_PID:-46110}
RUNTIME_DIR=${TIEBREAK_RUNTIME_DIR:-${ROOT_DIR}/experiments/tiebreak_runtime_invariance_20260811}
CALIBRATION_DIR=${TIEBREAK_CALIBRATION_DIR:-${ROOT_DIR}/experiments/tiebreak_calibration_20260811}
COMPLETE_MARKER=${RUNTIME_DIR}/STRICT_FINAL_RUNTIME_COMPLETE

while [[ ! -f "${COMPLETE_MARKER}" ]]; do
  if [[ ! -r "/proc/${RUNTIME_PID}/cmdline" ]]; then
    echo "runtime queue ended without completion marker" >&2
    exit 1
  fi
  command_line=$(tr '\0' ' ' <"/proc/${RUNTIME_PID}/cmdline")
  if [[ "${command_line}" != *"run_strict_final_runtime_queue.sh"* ]]; then
    echo "runtime PID was reused before completion" >&2
    exit 1
  fi
  sleep 30
done

TIEBREAK_CALIBRATION_DIR="${CALIBRATION_DIR}" \
  bash "${CALIBRATION_DIR}/code_v1/run_calibration_multiscore_queue.sh"
date --iso-8601=seconds >"${CALIBRATION_DIR}/STRICT_FINAL_CALIBRATION_COMPLETE"
