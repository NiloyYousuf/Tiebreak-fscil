#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_FINAL_DIR:-${ROOT_DIR}/experiments/tiebreak_final_20260811}
CODE_DIR=${RUN_DIR}/code_v1
FINAL_VARIANT=${TIEBREAK_FINAL_VARIANT:-novel_only_pooled_clean}
export BIMC_ROOT=${ROOT_DIR}

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/logs"
for dataset in cifar100 cub200 miniimagenet; do
  python3 "${CODE_DIR}/derive_gatefree.py" "${dataset}" \
    --variants "${FINAL_VARIANT}" \
    --out "${RUN_DIR}/derived/${dataset}.json" \
    >"${RUN_DIR}/logs/derive_${dataset}.log" 2>&1
  python3 "${CODE_DIR}/run_exact_variants.py" "${dataset}" \
    --final-only \
    --operating "${RUN_DIR}/derived/${dataset}.json" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
