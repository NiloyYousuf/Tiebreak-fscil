#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_COMPACT_V2_DIR:-${ROOT_DIR}/experiments/tiebreak_compact_v2_20260811}
CODE_DIR=${RUN_DIR}/code_v1
DERIVATION_DIR=${TIEBREAK_DERIVATION_V2_DIR:-${ROOT_DIR}/experiments/tiebreak_derivation_v2_20260811}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

mount_point=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
mount_type=$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")
[[ "${mount_point}" == ${WORK_ROOT}/data && "${mount_type}" == ext4 ]]
test -x "${PYTHON_BIN}"
test -f "${CODE_DIR}/compact_tiebreak.py"
test -f "${CODE_DIR}/run_exact_variants.py"
for dataset in cifar100 cub200 miniimagenet; do
  test -f "${DERIVATION_DIR}/derived/${dataset}.json"
done

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/logs"
cp "${DERIVATION_DIR}"/derived/*.json "${RUN_DIR}/derived/"
"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_*compact*.py' -v \
  >"${RUN_DIR}/logs/unit_tests.log" 2>&1

for dataset in cifar100 cub200 miniimagenet; do
  "${PYTHON_BIN}" "${CODE_DIR}/run_exact_variants.py" "${dataset}" \
    --final-only \
    --operating "${RUN_DIR}/derived/${dataset}.json" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
