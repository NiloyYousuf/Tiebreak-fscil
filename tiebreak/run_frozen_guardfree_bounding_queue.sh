#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:?BIMC_ROOT is required}
RUN_DIR=${TIEBREAK_BOUNDING_DIR:-${ROOT_DIR}/experiments/tiebreak_final_guardfree_bounding_20260816}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:?TIEBREAK_PYTHON is required}
FINAL=failure2_semantic_soft
VARIANTS=(canonical failure2_semantic_soft component_no_bound)
export BIMC_ROOT=${ROOT_DIR}

case "${RUN_DIR}" in
  "${ROOT_DIR}"/experiments/tiebreak_final_guardfree_bounding_20260816) ;;
  *) printf 'unexpected run directory: %s\n' "${RUN_DIR}" >&2; exit 64 ;;
esac
test -x "${PYTHON_BIN}"
test -d "${CODE_DIR}"
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k*_seed*.json' | wc -l)" -eq 360
if test -f "${RUN_DIR}/COMPLETE"; then exit 0; fi
mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
date --iso-8601=seconds >"${RUN_DIR}/STARTED"
printf '%s\n' "${FINAL}" >"${RUN_DIR}/FROZEN_VARIANT"

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest test_design_tiebreak.py -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

cd "${CODE_DIR}"
joined_variants=$(IFS=,; echo "${VARIANTS[*]}")
for shots in 1 10 20; do
  mkdir -p "${RUN_DIR}/derived/k${shots}" "${RUN_DIR}/results/k${shots}" "${RUN_DIR}/analysis/k${shots}"
  for dataset in cifar100 cub200 miniimagenet; do
    for variant in "${VARIANTS[@]}"; do
      artifact="${RUN_DIR}/derived/k${shots}/${dataset}_bimc_ens_${variant}.json"
      if ! test -s "${artifact}"; then
        "${PYTHON_BIN}" derive_design_multiscore.py "${dataset}" bimc_ens "${variant}" \
          --shots "${shots}" --out "${artifact}" \
          >"${RUN_DIR}/logs/derive_k${shots}_${dataset}_${variant}.log" 2>&1
      fi
    done
    result="${RUN_DIR}/results/k${shots}/${dataset}.json"
    if ! test -s "${result}"; then
      "${PYTHON_BIN}" run_design_multiscore.py "${dataset}" --seeds 1-20 --shots "${shots}" \
        --anchors bimc_ens --variants "${joined_variants}" \
        --operating-dir "${RUN_DIR}/derived/k${shots}" --support-map-dir "${SUPPORT_DIR}" \
        --out "${result}" >"${RUN_DIR}/logs/eval_k${shots}_${dataset}.log" 2>&1
    fi
  done
  "${PYTHON_BIN}" analyze_design_multiscore.py --input-dir "${RUN_DIR}/results/k${shots}" \
    --out "${RUN_DIR}/analysis/k${shots}/analysis.json" \
    --markdown "${RUN_DIR}/analysis/k${shots}/RESULTS.md" --shots "${shots}" \
    --anchors bimc_ens --variants "${joined_variants}" \
    >"${RUN_DIR}/logs/analysis_k${shots}.log" 2>&1
done
sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
date --iso-8601=seconds >"${RUN_DIR}/COMPLETE"
