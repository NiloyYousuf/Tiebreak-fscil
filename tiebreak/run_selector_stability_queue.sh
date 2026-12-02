#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_SELECTOR_DIR:-${ROOT_DIR}/experiments/tiebreak_selector_stability_20260811}
CODE_DIR=${RUN_DIR}/code_v1
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_multishot_20260811}
SOURCE_DIR=${SHOT_DIR}/derived/k5
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test "$(find "${SOURCE_DIR}" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 18
mkdir -p "${RUN_DIR}/operating" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

"${PYTHON_BIN}" "${CODE_DIR}/prepare_selector_stability.py" \
  --source-dir "${SOURCE_DIR}" --out-dir "${RUN_DIR}/operating" \
  >"${RUN_DIR}/logs/prepare.log" 2>&1

settings=(ep03 ep06 ep12 off101 off211 salt_a salt_b \
  loo0 loo1 loo2 loo3 loo4 loo5)
datasets=(cifar100 cub200 miniimagenet)

derive_setting() {
  local setting=$1
  local dataset=$2
  local output=$3
  local extra=()
  case "${setting}" in
    ep03) extra=(--episodes 3) ;;
    ep12) extra=(--episodes 12) ;;
    off101) extra=(--episodes 6 --episode-offset 101) ;;
    off211) extra=(--episodes 6 --episode-offset 211) ;;
    salt_a) extra=(--episodes 6 --episode-salt strict-final-a) ;;
    salt_b) extra=(--episodes 6 --episode-salt strict-final-b) ;;
    loo0) extra=(--episode-indices 1,2,3,4,5) ;;
    loo1) extra=(--episode-indices 0,2,3,4,5) ;;
    loo2) extra=(--episode-indices 0,1,3,4,5) ;;
    loo3) extra=(--episode-indices 0,1,2,4,5) ;;
    loo4) extra=(--episode-indices 0,1,2,3,5) ;;
    loo5) extra=(--episode-indices 0,1,2,3,4) ;;
    *) return 2 ;;
  esac
  "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
    "${dataset}" bimc_ens --shots 5 --variant "${VARIANT}" \
    "${extra[@]}" --out "${output}"
}

for setting in "${settings[@]}"; do
  if [[ "${setting}" != ep06 ]]; then
    for dataset in "${datasets[@]}"; do
      artifact="${RUN_DIR}/operating/${setting}/${dataset}_bimc_ens.json"
      derive_setting "${setting}" "${dataset}" "${artifact}" \
        >"${RUN_DIR}/logs/derive_${setting}_${dataset}.log" 2>&1
    done
  fi
  mkdir -p "${RUN_DIR}/results/${setting}"
  for dataset in "${datasets[@]}"; do
    result="${RUN_DIR}/results/${setting}/${dataset}.json"
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
      --variant "${VARIANT}" \
      --shots 5 --support-map-dir "${SUPPORT_DIR}" \
      --operating-dir "${RUN_DIR}/operating/${setting}" --out "${result}" \
      >"${RUN_DIR}/logs/eval_${setting}_${dataset}.log" 2>&1
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_selector_stability.py" \
  --run-dir "${RUN_DIR}" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/operating/*/*.json >"${RUN_DIR}/OPERATING_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
