#!/usr/bin/env bash
set -Eeuo pipefail

# Portable selector-stability stage for workerb.  It preserves the canonical
# experiment matrix while replacing only the workera-specific mount assertions.
SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
RUN_DIR=${TIEBREAK_SELECTOR_DIR:-${RUN_ROOT}/selector_stability}
CODE_DIR=${RUN_ROOT}/code
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${RUN_ROOT}/multishot}
SOURCE_DIR=${SHOT_DIR}/derived/k5
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
VARIANT=${TIEBREAK_VARIANT:-repaired}
EXPECTED_MOUNT=${TIEBREAK_EXPECTED_MOUNT:-${WORK_ROOT}/newVolume}
EXPECTED_FSTYPE=${TIEBREAK_EXPECTED_FSTYPE:-fuseblk}

export BIMC_ROOT=${SOURCE_ROOT}
mkdir -p "${RUN_DIR}/operating" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
failed_marker=${RUN_DIR}/FAILED
complete_marker=${RUN_DIR}/COMPLETE
rm -f -- "${failed_marker}" "${complete_marker}"
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${failed_marker}"; exit "${status}"' ERR

[[ "$(findmnt -n -o TARGET -T "${SOURCE_ROOT}")" == "${EXPECTED_MOUNT}" ]]
[[ "$(findmnt -n -o FSTYPE -T "${SOURCE_ROOT}")" == "${EXPECTED_FSTYPE}" ]]
test -x "${PYTHON_BIN}"
test "$(find "${SOURCE_DIR}" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 18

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

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "${VARIANT}" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
payload = json.loads(path.read_text())
ok = (
    payload.get("schema") == "tiebreak_compact-multiscore-exact-eval-v1"
    and payload.get("dataset") == sys.argv[2]
    and payload.get("completed_seeds") == list(range(1, 21))
    and payload.get("variant") == sys.argv[3]
    and payload.get("integrity", {}).get("all_pass") is True
    and payload.get("integrity", {}).get("final_method_revision")
        == "final-repaired-isotropic-prior-stable-ties-v2"
)
raise SystemExit(0 if ok else 1)
PY
}

for setting in "${settings[@]}"; do
  if [[ "${setting}" != ep06 ]]; then
    for dataset in "${datasets[@]}"; do
      artifact=${RUN_DIR}/operating/${setting}/${dataset}_bimc_ens.json
      derive_setting "${setting}" "${dataset}" "${artifact}" \
        >"${RUN_DIR}/logs/derive_${setting}_${dataset}.log" 2>&1
    done
  fi
  mkdir -p "${RUN_DIR}/results/${setting}"
  for dataset in "${datasets[@]}"; do
    result=${RUN_DIR}/results/${setting}/${dataset}.json
    if complete_result "${result}" "${dataset}"; then
      printf 'validated result; skipping %s/%s\n' "${setting}" "${dataset}"
      continue
    fi
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
      --variant "${VARIANT}" --shots 5 --support-map-dir "${SUPPORT_DIR}" \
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
printf 'completed=%s\n' "$(date --iso-8601=seconds)" >"${complete_marker}"
trap - ERR
rm -f -- "${failed_marker}"
