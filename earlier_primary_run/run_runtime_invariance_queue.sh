#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_RUNTIME_DIR:-${ROOT_DIR}/experiments/tiebreak_runtime_invariance_20260811}
CODE_DIR=${TIEBREAK_RUNTIME_CODE_DIR:-${RUN_DIR}/code_v1}
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_multishot_20260811}
OPERATING_DIR=${SHOT_DIR}/derived/k5
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
mkdir -p "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

for pass in first second; do
  "${PYTHON_BIN}" "${CODE_DIR}/audit_runtime_invariance.py" \
    --variant "${VARIANT}" \
    --operating-dir "${OPERATING_DIR}" --support-dir "${SUPPORT_DIR}" \
    --repeats 5 --out "${RUN_DIR}/results/${pass}.json" \
    >"${RUN_DIR}/logs/${pass}.log" 2>&1
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_runtime_invariance.py" \
  --first "${RUN_DIR}/results/first.json" \
  --second "${RUN_DIR}/results/second.json" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
