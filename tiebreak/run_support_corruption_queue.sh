#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_CORRUPTION_DIR:-${ROOT_DIR}/experiments/tiebreak_support_corruption_20260811}
CODE_DIR=${RUN_DIR}/code_v1
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_multishot_20260811}
OPERATING_DIR=${SHOT_DIR}/derived/k5
CLEAN_DIR=${SHOT_DIR}/results/rederived/k5
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test "$(find "${OPERATING_DIR}" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 18
test "$(find "${CLEAN_DIR}" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 3
mkdir -p "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

modes=(drop_one duplicate_one cross_class_one base_mismatch_one antipodal_outlier_one)
datasets=(cifar100 cub200 miniimagenet)
for mode in "${modes[@]}"; do
  mkdir -p "${RUN_DIR}/results/${mode}"
  for dataset in "${datasets[@]}"; do
    result="${RUN_DIR}/results/${mode}/${dataset}.json"
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
      --variant "${VARIANT}" \
      --shots 5 --support-map-dir "${SUPPORT_DIR}" \
      --support-corruption "${mode}" --operating-dir "${OPERATING_DIR}" \
      --out "${result}" >"${RUN_DIR}/logs/eval_${mode}_${dataset}.log" 2>&1
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_support_corruption.py" \
  --run-dir "${RUN_DIR}" --clean-dir "${CLEAN_DIR}" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
