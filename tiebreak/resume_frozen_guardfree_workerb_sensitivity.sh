#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
MULTISHOT=${EXP}/tiebreak_final_guardfree_multishot_20260816
RUN=${EXP}/tiebreak_operating_sensitivity_20260811_final_guardfree_20260816
CODE=${RUN}/code_v2
QUEUE=${CODE}/run_operating_sensitivity_queue.sh
FINAL=failure2_semantic_soft
export BIMC_ROOT=${ROOT_DIR}

test "$(hostname)" = WORKERB-M-Lab
test -x "${PYTHON_BIN}"
test -f "${RUN}/FAILED"
test ! -f "${RUN}/COMPLETE"
test -f "${CODE}/build_operating_sensitivity.py"
test -f "${CODE}/run_exact_multiscore.py"
test -f "${CODE}/analyze_operating_sensitivity.py"
test "$(find "${MULTISHOT}/derived/k5" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 18
test "$(find "${RUN}/analysis" -type f 2>/dev/null | wc -l)" -eq 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')"

"${PYTHON_BIN}" - "${RUN}" "${FINAL}" <<'PY'
import json
import pathlib
import sys

run = pathlib.Path(sys.argv[1])
variant = sys.argv[2]
files = sorted((run / "results").glob("*/*.json"))
assert len(files) <= 48
for path in files:
    payload = json.loads(path.read_text())
    assert payload["schema"] == "tiebreak_compact-multiscore-exact-eval-v1"
    assert payload["variant"] == variant
    assert payload["completed_seeds"] == list(range(1, 21))
    assert payload["integrity"]["all_pass"] is True
print("preserving validated sensitivity results:", len(files))
PY

env TIEBREAK_SENSITIVITY_DIR="${RUN}" \
  TIEBREAK_SENSITIVITY_CODE_DIR="${CODE}" \
  TIEBREAK_MULTISHOT_DIR="${MULTISHOT}" \
  TIEBREAK_EXPECTED_MOUNT="${WORK_ROOT}/newVolume" \
  TIEBREAK_EXPECTED_FSTYPE="fuseblk" \
  TIEBREAK_PYTHON="${PYTHON_BIN}" TIEBREAK_VARIANT="${FINAL}" \
  bash "${QUEUE}" >"${EXP}/tiebreak_operating_sensitivity_20260811_final_guardfree_20260816.resume.log" 2>&1

"${PYTHON_BIN}" - "${RUN}" "${FINAL}" <<'PY'
import json
import pathlib
import sys

run = pathlib.Path(sys.argv[1])
variant = sys.argv[2]
operating = sorted((run / "operating").glob("*/*.json"))
results = sorted((run / "results").glob("*/*.json"))
assert len(operating) == 288, len(operating)
assert len(results) == 48, len(results)
for path in operating:
    payload = json.loads(path.read_text())
    assert payload["schema"] == "tiebreak_compact-multiscore-diagnostic-operating-v1"
    assert payload["variant"] == variant
for path in results:
    payload = json.loads(path.read_text())
    assert payload["schema"] == "tiebreak_compact-multiscore-exact-eval-v1"
    assert payload["variant"] == variant
    assert payload["completed_seeds"] == list(range(1, 21))
    assert payload["integrity"]["all_pass"] is True
analysis = json.loads((run / "analysis" / "analysis.json").read_text())
assert analysis["schema"] == "tiebreak_operating-sensitivity-analysis-v2"
assert analysis["all_pass"] is True
print("validated operating sensitivity:", len(operating), "operating files,", len(results), "results")
PY

mv -- "${RUN}/FAILED" "${RUN}/FAILED_RESOLVED_CODE_DIRECTORY_20260816"
printf '%s\n' workerb >"${RUN}/HOST"
printf '%s\n' "${FINAL}" >"${RUN}/FROZEN_VARIANT"
date --iso-8601=seconds >"${RUN}/COMPLETE"
exec bash "${SOURCE}/run_frozen_guardfree_workerb.sh"
