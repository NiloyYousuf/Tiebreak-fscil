#!/bin/bash
# Regenerate the paper's core five-shot evidence under both the submitted rule
# and the promoted rule, on identical seeds, supports, queries, and order.
#
# canonical is rerun rather than reused so that every comparison in the paper
# comes from one harness version; it also re-proves parity with the published
# numbers end to end.
set -u

export BIMC_ROOT=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
ROOT_DIR=${BIMC_ROOT}
SOURCE_DIR=${ROOT_DIR}/experiments/tiebreak_campaign_upgrade_source_20260815
RUN_DIR=${ROOT_DIR}/experiments/tiebreak_campaign_upgrade_20260815
CODE_DIR=${RUN_DIR}/code_v1
MAPS=${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps
SEEDS=1-20
SHOTS=5
ANCHORS=clip_zeroshot,cosine_ncm,teen,shared_lda,bimc_sgl,bimc_ens
VARIANTS="canonical failure2_base_guard_semantic_soft"

mkdir -p "${RUN_DIR}/logs" "${CODE_DIR}"
cp -a -- "${SOURCE_DIR}/." "${CODE_DIR}/"
rm -rf "${CODE_DIR}/__pycache__"

date --iso-8601=seconds >"${RUN_DIR}/STARTED"

# Fail closed if the tested invariants do not hold on this snapshot.
"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_*.py' \
  >"${RUN_DIR}/logs/unit_tests.log" 2>&1
if [[ $? -ne 0 ]]; then
  echo "unit tests failed; refusing to run" >"${RUN_DIR}/ABORTED"
  exit 1
fi

cd "${CODE_DIR}" || exit 1

for variant in ${VARIANTS}; do
  mkdir -p "${RUN_DIR}/${variant}/derived" "${RUN_DIR}/${variant}/results"
  echo "=== derive ${variant} $(date --iso-8601=seconds) ==="
  for dataset in cifar100 cub200 miniimagenet; do
    for anchor in clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens; do
      out="${RUN_DIR}/${variant}/derived/${dataset}_${anchor}.json"
      test -f "${out}" && continue
      "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        "${dataset}" "${anchor}" \
        --shots "${SHOTS}" \
        --variant "${variant}" \
        --out "${out}" \
        >>"${RUN_DIR}/logs/derive_${variant}.log" 2>&1 \
        || echo "DERIVE_FAIL ${variant} ${dataset} ${anchor}"
    done
  done

  echo "=== eval ${variant} $(date --iso-8601=seconds) ==="
  for dataset in cifar100 cub200 miniimagenet; do
    out="${RUN_DIR}/${variant}/results/${dataset}.json"
    test -f "${out}" && continue
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
      --seeds "${SEEDS}" \
      --shots "${SHOTS}" \
      --anchors "${ANCHORS}" \
      --variant "${variant}" \
      --operating-dir "${RUN_DIR}/${variant}/derived" \
      --support-map-dir "${MAPS}" \
      --out "${out}" \
      >"${RUN_DIR}/logs/eval_${variant}_${dataset}.log" 2>&1 \
      || echo "EVAL_FAIL ${variant} ${dataset}"
    echo "  ${variant}/${dataset} done $(date --iso-8601=seconds)"
  done
done

sha256sum "${CODE_DIR}"/*.py >"${RUN_DIR}/CODE_SHA256SUMS"
date --iso-8601=seconds >"${RUN_DIR}/COMPLETE"
echo "QUEUE_COMPLETE $(date --iso-8601=seconds)"
