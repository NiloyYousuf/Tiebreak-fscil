#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_COMPACT_DIR:-${ROOT_DIR}/experiments/tiebreak_compact_parity_20260811}
CODE_DIR=${RUN_DIR}/code_v2
SOURCE_FINAL_DIR=${TIEBREAK_SOURCE_FINAL_DIR:-${ROOT_DIR}/experiments/tiebreak_final_20260811}
export BIMC_ROOT=${ROOT_DIR}

test -f "${CODE_DIR}/compact_tiebreak.py"
test -f "${CODE_DIR}/run_exact_variants.py"
for dataset in cifar100 cub200 miniimagenet; do
  test -f "${SOURCE_FINAL_DIR}/derived/${dataset}.json"
done

mkdir -p "${RUN_DIR}/results" "${RUN_DIR}/logs"
for dataset in cifar100 cub200 miniimagenet; do
  python3 "${CODE_DIR}/run_exact_variants.py" "${dataset}" \
    --final-only \
    --operating "${SOURCE_FINAL_DIR}/derived/${dataset}.json" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
