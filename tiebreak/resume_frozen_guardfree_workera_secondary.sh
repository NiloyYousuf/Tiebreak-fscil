#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
MULTISHOT=${EXP}/tiebreak_final_guardfree_multishot_20260816
RUN=${EXP}/tiebreak_support_corruption_20260811_final_guardfree_20260816
QUEUE=${RUN}/code_v1/run_support_corruption_queue.sh
FINAL=failure2_semantic_soft

test "$(hostname)" = cse-System-Product-Name
test -x "${PYTHON_BIN}"
test -f "${QUEUE}"
test -f "${MULTISHOT}/COMPLETE"
test -f "${MULTISHOT}/SYNCED_FROM_WORKERB"
test "$(tr -d '\n' <"${MULTISHOT}/FROZEN_VARIANT")" = "${FINAL}"
test "$(find "${MULTISHOT}/derived" -type f -name '*.json' | wc -l)" -eq 108
test "$(find "${MULTISHOT}/results" -type f -name '*.json' | wc -l)" -eq 36

if test -f "${RUN}/FAILED"; then
  resolved=${RUN}/FAILED_RESOLVED_SYNCHRONIZATION_RACE_20260816
  test ! -e "${resolved}"
  mv -- "${RUN}/FAILED" "${resolved}"
fi

env BIMC_ROOT="${ROOT_DIR}" TIEBREAK_CORRUPTION_DIR="${RUN}" \
  TIEBREAK_MULTISHOT_DIR="${MULTISHOT}" TIEBREAK_PYTHON="${PYTHON_BIN}" \
  TIEBREAK_VARIANT="${FINAL}" bash "${QUEUE}" \
  >"${EXP}/tiebreak_support_corruption_20260811_final_guardfree_20260816.resume.log" 2>&1

"${PYTHON_BIN}" - "${RUN}" "${FINAL}" <<'PY'
import json, pathlib, sys
r=pathlib.Path(sys.argv[1]); variant=sys.argv[2]
files=list((r/'results').glob('*/*.json'))
assert len(files)==15
for p in files:
    d=json.loads(p.read_text())
    assert d['variant']==variant
    assert d['completed_seeds']==list(range(1,21))
    assert d['integrity']['all_pass'] is True
assert (r/'analysis/analysis.json').is_file()
assert (r/'analysis/RESULTS.md').is_file()
print('validated support-corruption results:',len(files))
PY
printf '%s\n' workera >"${RUN}/HOST"
printf '%s\n' "${FINAL}" >"${RUN}/FROZEN_VARIANT"
date --iso-8601=seconds >"${RUN}/COMPLETE"
exec bash "${SOURCE}/run_frozen_guardfree_workera.sh"
