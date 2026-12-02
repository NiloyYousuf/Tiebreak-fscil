#!/bin/bash
# Complete the design-control set the supplement reports.
#
# The ladder run covered the eight arms needed to judge whether each component
# earns its place.  The supplement additionally reports nine alternative
# formulations, so those are derived here and the whole set is then evaluated in
# ONE matched pass per dataset -- every arm must see the same seeds, supports,
# queries and session order for the table's comparisons to mean anything.
set -u

export BIMC_ROOT=${BIMC_ROOT}
PY=${CONDA_ENV}/bin/python
EXP=${BIMC_ROOT}/experiments
RUN=${EXP}/tiebreak_design_controls_20260815
CODE=${RUN}/code_v1
MAPS=${EXP}/ojcs_extensions_20260810/support_maps
SEEDS=1-20
SHOTS=5
ANCHORS="clip_zeroshot cosine_ncm bimc_ens"

LADDER="cosine heteroscedastic pooled_raw canonical support_selected_semantic_predictive_t failure2_base_anchor_guard failure2_semantic_soft failure2_base_guard_semantic_soft"
EXTRA="all_pairs class_name_axis directed_mean_axis forward_axis global_lda heteroscedastic_raw reverse_axis student_t unit_axis"
ALL="${LADDER} ${EXTRA}"

LOG=${EXP}/design_controls_complete.log
say() { echo "[$(date --iso-8601=seconds)] $*" | tee -a "${LOG}"; }

say "=== completing design controls: $(echo ${EXTRA} | wc -w) new arms, $(echo ${ALL} | wc -w) total ==="
cd "${CODE}" || exit 1

for dataset in cifar100 cub200 miniimagenet; do
  for anchor in ${ANCHORS}; do
    for variant in ${EXTRA}; do
      out="${RUN}/derived/${dataset}_${anchor}_${variant}.json"
      test -f "${out}" && continue
      "${PY}" "${CODE}/derive_design_multiscore.py" "${dataset}" "${anchor}" "${variant}" \
        --shots "${SHOTS}" --out "${out}" >>"${RUN}/logs/derive_extra.log" 2>&1 \
        || say "DERIVE_FAIL ${dataset} ${anchor} ${variant}"
    done
  done
  say "derived ${dataset}"
done

joined_anchors=$(echo ${ANCHORS} | tr ' ' ',')
joined_all=$(echo ${ALL} | tr ' ' ',')

# Re-evaluate every arm together; the previous 8-arm results are superseded
# rather than merged, so no table can mix two evaluation passes.
mkdir -p "${RUN}/results_full"
for dataset in cifar100 cub200 miniimagenet; do
  out="${RUN}/results_full/${dataset}.json"
  test -f "${out}" && continue
  "${PY}" "${CODE}/run_design_multiscore.py" "${dataset}" \
    --seeds "${SEEDS}" --shots "${SHOTS}" \
    --anchors "${joined_anchors}" --variants "${joined_all}" \
    --operating-dir "${RUN}/derived" --support-map-dir "${MAPS}" \
    --out "${out}" >"${RUN}/logs/eval_full_${dataset}.log" 2>&1 \
    || say "EVAL_FAIL ${dataset}"
  say "evaluated ${dataset}"
done

"${PY}" "${CODE}/analyze_design_multiscore.py" \
  --input-dir "${RUN}/results_full" \
  --out "${RUN}/analysis_full/analysis.json" \
  --markdown "${RUN}/analysis_full/RESULTS.md" \
  --anchors "${joined_anchors}" --variants "${joined_all}" \
  >>"${RUN}/logs/analysis_full.log" 2>&1 || say "ANALYSIS_FAIL"

date --iso-8601=seconds >"${RUN}/COMPLETE_FULL"
say "=== design controls complete ==="
