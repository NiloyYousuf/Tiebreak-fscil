#!/bin/bash
# Table-2 component ladder for the promoted rule, on one matched set of draws.
#
# Every row is evaluated on the same seeds, supports, queries and session order,
# so the ladder answers one question directly: does each component still earn
# its complexity, or can something be dropped?
#
#   cosine                                  axis only
#   heteroscedastic                         axis + bound
#   pooled_raw                              axis + pool
#   canonical                               axis + pool + bound   (paper's Full TIEBREAK)
#   support_selected_semantic_predictive_t  + semantic axis selection, predictive t
#   failure2_base_anchor_guard              + base-anchor guard
#   failure2_semantic_soft                  + soft semantic fusion
#   failure2_base_guard_semantic_soft       + both                (promoted)
set -u

export BIMC_ROOT=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
ROOT_DIR=${BIMC_ROOT}
SOURCE_DIR=${ROOT_DIR}/experiments/tiebreak_campaign_upgrade_source_20260815
RUN_DIR=${ROOT_DIR}/experiments/tiebreak_design_controls_20260815
CODE_DIR=${RUN_DIR}/code_v1
MAPS=${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps
SEEDS=1-20
SHOTS=5
ANCHORS="clip_zeroshot cosine_ncm bimc_ens"
VARIANTS="cosine heteroscedastic pooled_raw canonical support_selected_semantic_predictive_t failure2_base_anchor_guard failure2_semantic_soft failure2_base_guard_semantic_soft"

mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/derived" "${RUN_DIR}/results" "${CODE_DIR}"
cp -a -- "${SOURCE_DIR}/." "${CODE_DIR}/"
rm -rf "${CODE_DIR}/__pycache__"
date --iso-8601=seconds >"${RUN_DIR}/STARTED"

"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_*.py' \
  >"${RUN_DIR}/logs/unit_tests.log" 2>&1
if [[ $? -ne 0 ]]; then
  echo "unit tests failed; refusing to run" >"${RUN_DIR}/ABORTED"
  exit 1
fi

cd "${CODE_DIR}" || exit 1

echo "=== derivations $(date --iso-8601=seconds) ==="
for dataset in cifar100 cub200 miniimagenet; do
  for anchor in ${ANCHORS}; do
    for variant in ${VARIANTS}; do
      out="${RUN_DIR}/derived/${dataset}_${anchor}_${variant}.json"
      test -f "${out}" && continue
      "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
        "${dataset}" "${anchor}" "${variant}" \
        --shots "${SHOTS}" \
        --out "${out}" \
        >>"${RUN_DIR}/logs/derive.log" 2>&1 \
        || echo "DERIVE_FAIL ${dataset} ${anchor} ${variant}"
    done
  done
  echo "  derived ${dataset} $(date --iso-8601=seconds)"
done

joined_anchors=$(echo ${ANCHORS} | tr ' ' ',')
joined_variants=$(echo ${VARIANTS} | tr ' ' ',')

echo "=== evaluations $(date --iso-8601=seconds) ==="
for dataset in cifar100 cub200 miniimagenet; do
  out="${RUN_DIR}/results/${dataset}.json"
  test -f "${out}" && continue
  "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
    --seeds "${SEEDS}" \
    --shots "${SHOTS}" \
    --anchors "${joined_anchors}" \
    --variants "${joined_variants}" \
    --operating-dir "${RUN_DIR}/derived" \
    --support-map-dir "${MAPS}" \
    --out "${out}" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1 \
    || echo "EVAL_FAIL ${dataset}"
  echo "  evaluated ${dataset} $(date --iso-8601=seconds)"
done

sha256sum "${CODE_DIR}"/*.py >"${RUN_DIR}/CODE_SHA256SUMS"
date --iso-8601=seconds >"${RUN_DIR}/COMPLETE"
echo "QUEUE_COMPLETE $(date --iso-8601=seconds)"
