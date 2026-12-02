#!/bin/bash
# Post-promotion one-change ablations of the submitted TIEBREAK rule.
#
# This run is explanatory only.  It evaluates the already promoted method and
# its component removals on the reserved seed-61--80 support manifests; no arm
# may replace the promoted rule after target inspection.
set -euo pipefail

export BIMC_ROOT=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXPERIMENTS=${BIMC_ROOT}/experiments
RUN_DIR=${EXPERIMENTS}/tiebreak_final_components_20260816
CODE_DIR=${RUN_DIR}/code_v1
SOURCE_DERIVATIONS=${EXPERIMENTS}/tiebreak_design_controls_20260815/derived
SUPPORT_MAPS=${EXPERIMENTS}/tiebreak_final_failure_20260814/support_maps_seed61_80
SEEDS=61-80
SHOTS=5
ANCHORS="clip_zeroshot cosine_ncm bimc_ens"
REUSED="canonical failure2_base_anchor_guard failure2_semantic_soft failure2_base_guard_semantic_soft"
NEW="component_no_bound component_separate_predictive component_plugin_gaussian component_comparative_only component_forward_axis component_reverse_axis component_all_pairs"
ALL="${REUSED} ${NEW}"
LOG=${RUN_DIR}/queue.log

say() { echo "[$(date --iso-8601=seconds)] $*" | tee -a "${LOG}"; }

test -d "${CODE_DIR}"
test -d "${SOURCE_DERIVATIONS}"
test -d "${SUPPORT_MAPS}"
mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

cd "${CODE_DIR}"
"${PYTHON_BIN}" -m unittest test_design_tiebreak.py >"${RUN_DIR}/logs/unit.log" 2>&1
say "unit tests passed"

for dataset in cifar100 cub200 miniimagenet; do
  for anchor in ${ANCHORS}; do
    for variant in ${REUSED}; do
      source=${SOURCE_DERIVATIONS}/${dataset}_${anchor}_${variant}.json
      target=${RUN_DIR}/derived/${dataset}_${anchor}_${variant}.json
      test -f "${source}"
      test -f "${target}" || cp "${source}" "${target}"
    done
    for variant in ${NEW}; do
      target=${RUN_DIR}/derived/${dataset}_${anchor}_${variant}.json
      test -f "${target}" && continue
      "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
        "${dataset}" "${anchor}" "${variant}" --shots "${SHOTS}" \
        --out "${target}" >>"${RUN_DIR}/logs/derive_${dataset}.log" 2>&1
    done
  done
  say "derived ${dataset}"
done

joined_anchors=$(echo ${ANCHORS} | tr ' ' ',')
joined_variants=$(echo ${ALL} | tr ' ' ',')
for dataset in cifar100 cub200 miniimagenet; do
  target=${RUN_DIR}/results/${dataset}.json
  if ! test -f "${target}"; then
    "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
      --seeds "${SEEDS}" --shots "${SHOTS}" \
      --anchors "${joined_anchors}" --variants "${joined_variants}" \
      --operating-dir "${RUN_DIR}/derived" --support-map-dir "${SUPPORT_MAPS}" \
      --out "${target}" >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
  fi
  say "evaluated ${dataset}"
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_design_multiscore.py" \
  --input-dir "${RUN_DIR}/results" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" --shots "${SHOTS}" \
  --seeds "${SEEDS}" --anchors "${joined_anchors}" \
  --variants "${joined_variants}" >"${RUN_DIR}/logs/analysis.log" 2>&1

(cd "${RUN_DIR}" && sha256sum code_v1/*.py code_v1/*.sh >CODE_SHA256SUMS)
(cd "${RUN_DIR}" && sha256sum derived/*.json >DERIVATION_SHA256SUMS)
(cd "${RUN_DIR}" && sha256sum results/*.json >RESULT_SHA256SUMS)
(cd "${RUN_DIR}" && sha256sum analysis/analysis.json analysis/RESULTS.md >ANALYSIS_SHA256SUMS)
date --iso-8601=seconds >"${RUN_DIR}/COMPLETE"
say "final component ablations complete"
