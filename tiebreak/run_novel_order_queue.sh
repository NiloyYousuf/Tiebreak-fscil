#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_ORDER_DIR:-${ROOT_DIR}/experiments/tiebreak_novel_orders_20260811}
CODE_DIR=${RUN_DIR}/code_v1
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_multishot_20260811}
OPERATING_DIR=${SHOT_DIR}/derived/k5
CLEAN_DIR=${SHOT_DIR}/results/rederived/k5
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
mkdir -p "${RUN_DIR}/orders" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

"${PYTHON_BIN}" "${CODE_DIR}/prepare_novel_orders.py" \
  --support-dir "${SUPPORT_DIR}" --out-dir "${RUN_DIR}/orders" --alternatives 10 \
  >"${RUN_DIR}/logs/prepare.log" 2>&1

for dataset in cifar100 cub200 miniimagenet; do
  for order_id in $(seq -w 0 10); do
    manifest="${RUN_DIR}/orders/${dataset}_order${order_id}.json"
    result="${RUN_DIR}/results/${dataset}_order${order_id}.json"
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
      --variant "${VARIANT}" \
      --shots 5 --support-map-dir "${SUPPORT_DIR}" \
      --operating-dir "${OPERATING_DIR}" --novel-order "${manifest}" \
      --out "${result}" >"${RUN_DIR}/logs/eval_${dataset}_order${order_id}.log" 2>&1
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_novel_orders.py" \
  --run-dir "${RUN_DIR}" --clean-dir "${CLEAN_DIR}" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/orders/*.json >"${RUN_DIR}/ORDER_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
