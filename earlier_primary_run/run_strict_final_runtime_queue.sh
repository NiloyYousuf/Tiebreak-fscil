#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
PREVIOUS_PID=${TIEBREAK_FAILURE_ORDER_PID:-44948}
FAILURE_DIR=${TIEBREAK_FAILURE_DIR:-${ROOT_DIR}/experiments/tiebreak_rich_failures_20260811}
RUNTIME_DIR=${TIEBREAK_RUNTIME_DIR:-${ROOT_DIR}/experiments/tiebreak_runtime_invariance_20260811}
COMPLETE_MARKER=${FAILURE_DIR}/STRICT_FINAL_FAILURE_ORDER_COMPLETE

while [[ ! -f "${COMPLETE_MARKER}" ]]; do
  if [[ ! -r "/proc/${PREVIOUS_PID}/cmdline" ]]; then
    echo "failure/order queue ended without completion marker" >&2
    exit 1
  fi
  command_line=$(tr '\0' ' ' <"/proc/${PREVIOUS_PID}/cmdline")
  if [[ "${command_line}" != *"run_strict_final_failure_order_queue.sh"* ]]; then
    echo "failure/order PID was reused before completion" >&2
    exit 1
  fi
  sleep 30
done

TIEBREAK_RUNTIME_DIR="${RUNTIME_DIR}" \
  bash "${RUNTIME_DIR}/code_v1/run_runtime_invariance_queue.sh"
date --iso-8601=seconds >"${RUNTIME_DIR}/STRICT_FINAL_RUNTIME_COMPLETE"
