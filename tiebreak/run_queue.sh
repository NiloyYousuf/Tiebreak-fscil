#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_RUN_DIR:-${ROOT_DIR}/experiments/tiebreak_exact_suite_20260811}
CODE_DIR=${RUN_DIR}/code_v1
export BIMC_ROOT=${ROOT_DIR}

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/logs"
for dataset in cifar100 cub200 miniimagenet; do
  python3 "${CODE_DIR}/derive_gatefree.py" "${dataset}" \
    --out "${RUN_DIR}/derived/${dataset}.json" \
    >"${RUN_DIR}/logs/derive_${dataset}.log" 2>&1
  python3 "${CODE_DIR}/run_exact_variants.py" "${dataset}" \
    --operating "${RUN_DIR}/derived/${dataset}.json" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

python3 "${CODE_DIR}/analyze_gatefree.py" \
  --results "${RUN_DIR}/results" \
  --json-out "${RUN_DIR}/analysis.json" \
  --md-out "${RUN_DIR}/RESULTS.md" \
  >"${RUN_DIR}/logs/analyze.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
