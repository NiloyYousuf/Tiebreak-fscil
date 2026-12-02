#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
EXTENDED_PID=${TIEBREAK_EXTENDED_PID:-41401}
MEMBER_DIR=${TIEBREAK_MEMBER_DIR:-${ROOT_DIR}/experiments/tiebreak_prompt_members_20260811}
ORDER_DIR=${TIEBREAK_ORDER_DIR:-${ROOT_DIR}/experiments/tiebreak_novel_orders_20260811}
CORRUPTION_DIR=${TIEBREAK_CORRUPTION_DIR:-${ROOT_DIR}/experiments/tiebreak_support_corruption_20260811}
FAILURE_DIR=${TIEBREAK_FAILURE_DIR:-${ROOT_DIR}/experiments/tiebreak_rich_failures_20260811}
COMPLETE_MARKER=${MEMBER_DIR}/STRICT_FINAL_EXTENDED_COMPLETE

while [[ ! -f "${COMPLETE_MARKER}" ]]; do
  if [[ ! -r "/proc/${EXTENDED_PID}/cmdline" ]]; then
    echo "extended strict-final queue ended without completion marker" >&2
    exit 1
  fi
  command_line=$(tr '\0' ' ' <"/proc/${EXTENDED_PID}/cmdline")
  if [[ "${command_line}" != *"run_strict_final_extended_queue.sh"* ]]; then
    echo "extended strict-final PID was reused before completion" >&2
    exit 1
  fi
  sleep 30
done

TIEBREAK_ORDER_DIR="${ORDER_DIR}" \
  bash "${ORDER_DIR}/code_v1/run_novel_order_queue.sh"
"${PYTHON_BIN}" - "${ORDER_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
d=json.loads(pathlib.Path(sys.argv[1]).read_text())
if not d.get("all_pass"): raise SystemExit("novel-order campaign failed")
PY

TIEBREAK_CORRUPTION_DIR="${CORRUPTION_DIR}" \
  bash "${CORRUPTION_DIR}/code_v1/run_support_corruption_queue.sh"
"${PYTHON_BIN}" - "${CORRUPTION_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
d=json.loads(pathlib.Path(sys.argv[1]).read_text())
if not d.get("all_pass"): raise SystemExit("support-corruption campaign failed")
PY

TIEBREAK_FAILURE_DIR="${FAILURE_DIR}" \
  bash "${FAILURE_DIR}/code_v1/run_rich_failure_queue.sh"
"${PYTHON_BIN}" - "${FAILURE_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
d=json.loads(pathlib.Path(sys.argv[1]).read_text())
if not d.get("all_pass"): raise SystemExit("rich failure campaign failed")
PY

date --iso-8601=seconds >"${FAILURE_DIR}/STRICT_FINAL_FAILURE_ORDER_COMPLETE"
