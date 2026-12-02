#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
MULTISHOT=${EXP}/tiebreak_final_guardfree_multishot_20260816
RUN=${EXP}/tiebreak_runtime_invariance_20260811_final_guardfree_20260816
CODE=${RUN}/code_v2
QUEUE=${CODE}/run_runtime_invariance_queue.sh
FINAL=failure2_semantic_soft

test "$(hostname)" = WORKERB-M-Lab
test -x "${PYTHON_BIN}"
test -f "${RUN}/FAILED"
test -f "${CODE}/audit_runtime_invariance.py"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')"

mv -- "${RUN}/FAILED" "${RUN}/FAILED_RESOLVED_CODE_DIRECTORY_20260816"
env BIMC_ROOT="${ROOT_DIR}" TIEBREAK_RUNTIME_DIR="${RUN}" \
  TIEBREAK_RUNTIME_CODE_DIR="${CODE}" TIEBREAK_MULTISHOT_DIR="${MULTISHOT}" \
  TIEBREAK_PYTHON="${PYTHON_BIN}" TIEBREAK_VARIANT="${FINAL}" \
  bash "${QUEUE}" >"${EXP}/tiebreak_runtime_invariance_20260811_final_guardfree_20260816.resume.log" 2>&1

"${PYTHON_BIN}" - "${RUN}" <<'PY'
import json, pathlib, sys
r=pathlib.Path(sys.argv[1])
files=sorted((r/'results').glob('*.json')); assert len(files)==2
for p in files:
    d=json.loads(p.read_text()); assert d.get('all_pass') is True
analysis=json.loads((r/'analysis/analysis.json').read_text())
assert analysis.get('all_pass') is True
print('validated runtime/invariance artifacts:',len(files))
PY
printf '%s\n' workerb >"${RUN}/HOST"
printf '%s\n' "${FINAL}" >"${RUN}/FROZEN_VARIANT"
date --iso-8601=seconds >"${RUN}/COMPLETE"
exec bash "${SOURCE}/run_frozen_guardfree_workerb.sh"
