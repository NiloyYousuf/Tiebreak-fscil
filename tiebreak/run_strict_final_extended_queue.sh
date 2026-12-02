#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
FOLLOWON_PID=${TIEBREAK_FOLLOWON_PID:-37716}
BACKBONE_DIR=${TIEBREAK_BACKBONE_DIR:-${ROOT_DIR}/experiments/tiebreak_backbones_20260811}
SENSITIVITY_DIR=${TIEBREAK_SENSITIVITY_DIR:-${ROOT_DIR}/experiments/tiebreak_operating_sensitivity_20260811}
SELECTOR_DIR=${TIEBREAK_SELECTOR_DIR:-${ROOT_DIR}/experiments/tiebreak_selector_stability_20260811}
MEMBER_DIR=${TIEBREAK_MEMBER_DIR:-${ROOT_DIR}/experiments/tiebreak_prompt_members_20260811}
COMPLETE_MARKER=${BACKBONE_DIR}/STRICT_FINAL_FOLLOWON_COMPLETE

while [[ ! -f "${COMPLETE_MARKER}" ]]; do
  if [[ ! -r "/proc/${FOLLOWON_PID}/cmdline" ]]; then
    echo "core strict-final queue ended without completion marker" >&2
    exit 1
  fi
  command_line=$(tr '\0' ' ' <"/proc/${FOLLOWON_PID}/cmdline")
  if [[ "${command_line}" != *"run_strict_final_followon_queue.sh"* ]]; then
    echo "core strict-final PID was reused before completion" >&2
    exit 1
  fi
  sleep 30
done

TIEBREAK_SENSITIVITY_DIR="${SENSITIVITY_DIR}" \
  bash "${SENSITIVITY_DIR}/code_v1/run_operating_sensitivity_queue.sh"
"${PYTHON_BIN}" - "${SENSITIVITY_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
d=json.loads(pathlib.Path(sys.argv[1]).read_text())
if not d.get("all_pass"): raise SystemExit("operating sensitivity failed")
PY

TIEBREAK_SELECTOR_DIR="${SELECTOR_DIR}" \
  bash "${SELECTOR_DIR}/code_v1/run_selector_stability_queue.sh"
"${PYTHON_BIN}" - "${SELECTOR_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
d=json.loads(pathlib.Path(sys.argv[1]).read_text())
if not d.get("all_pass"): raise SystemExit("selector stability failed")
PY

TIEBREAK_MEMBER_DIR="${MEMBER_DIR}" \
  bash "${MEMBER_DIR}/code_v1/run_pair_member_multiscore_queue.sh"
"${PYTHON_BIN}" - "${MEMBER_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
d=json.loads(pathlib.Path(sys.argv[1]).read_text())
if not d.get("all_pass"): raise SystemExit("prompt-member study failed")
PY

date --iso-8601=seconds >"${MEMBER_DIR}/STRICT_FINAL_EXTENDED_COMPLETE"
