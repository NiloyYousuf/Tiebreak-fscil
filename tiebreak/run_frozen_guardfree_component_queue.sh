#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:?BIMC_ROOT is required}
RUN_DIR=${TIEBREAK_COMPONENT_DIR:-${ROOT_DIR}/experiments/tiebreak_final_guardfree_components_20260816}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:?TIEBREAK_PYTHON is required}
FINAL=failure2_semantic_soft
VARIANTS=(
  canonical
  failure2_semantic_soft
  failure2_base_guard_semantic_soft
  component_no_bound
  component_separate_predictive
  component_plugin_gaussian
  component_comparative_only
  component_class_name_only
  component_equal_fusion
  component_forward_axis
  component_reverse_axis
  component_all_pairs
)
ANCHORS=(clip_zeroshot cosine_ncm bimc_ens)
export BIMC_ROOT=${ROOT_DIR}

case "${RUN_DIR}" in
  "${ROOT_DIR}"/experiments/tiebreak_final_guardfree_components_20260816) ;;
  *) printf 'unexpected run directory: %s\n' "${RUN_DIR}" >&2; exit 64 ;;
esac
test -x "${PYTHON_BIN}"
test -d "${CODE_DIR}"
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k5_seed*.json' | wc -l)" -eq 60
if test -f "${RUN_DIR}/COMPLETE"; then exit 0; fi
mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
date --iso-8601=seconds >"${RUN_DIR}/STARTED"
printf '%s\n' "${FINAL}" >"${RUN_DIR}/FROZEN_VARIANT"

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest discover -s . -p 'test_*.py'
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

cd "${CODE_DIR}"
for dataset in cifar100 cub200 miniimagenet; do
  for anchor in "${ANCHORS[@]}"; do
    for variant in "${VARIANTS[@]}"; do
      out="${RUN_DIR}/derived/${dataset}_${anchor}_${variant}.json"
      if ! test -s "${out}"; then
        "${PYTHON_BIN}" derive_design_multiscore.py "${dataset}" "${anchor}" "${variant}" \
          --shots 5 --out "${out}" >>"${RUN_DIR}/logs/derive_${dataset}.log" 2>&1
      fi
    done
  done
done

joined_variants=$(IFS=,; echo "${VARIANTS[*]}")
joined_anchors=$(IFS=,; echo "${ANCHORS[*]}")
for dataset in cifar100 cub200 miniimagenet; do
  out="${RUN_DIR}/results/${dataset}.json"
  if ! test -s "${out}"; then
    "${PYTHON_BIN}" run_design_multiscore.py "${dataset}" --seeds 1-20 --shots 5 \
      --anchors "${joined_anchors}" --variants "${joined_variants}" \
      --operating-dir "${RUN_DIR}/derived" --support-map-dir "${SUPPORT_DIR}" \
      --out "${out}" >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
  fi
done
"${PYTHON_BIN}" analyze_design_multiscore.py --input-dir "${RUN_DIR}/results" \
  --out "${RUN_DIR}/analysis/analysis.json" --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  --shots 5 --anchors "${joined_anchors}" --variants "${joined_variants}" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1
sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
date --iso-8601=seconds >"${RUN_DIR}/COMPLETE"

