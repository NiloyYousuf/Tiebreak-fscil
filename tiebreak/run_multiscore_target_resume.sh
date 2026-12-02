#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_MULTISCORE_DIR:-${ROOT_DIR}/experiments/tiebreak_multiscore_20260811}
CODE_DIR=${RUN_DIR}/code_v1
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ $(findmnt -n -o TARGET -T "${ROOT_DIR}") == ${WORK_ROOT}/data ]]
[[ $(findmnt -n -o FSTYPE -T "${ROOT_DIR}") == ext4 ]]
test -x "${PYTHON_BIN}"
for dataset in cifar100 cub200 miniimagenet; do
  for anchor in clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens; do
    test -f "${RUN_DIR}/derived/${dataset}_${anchor}.json"
  done
done

for dataset in cifar100 cub200 miniimagenet; do
  "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
    --operating-dir "${RUN_DIR}/derived" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_exact_multiscore.py" \
  --input-dir "${RUN_DIR}/results" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"

