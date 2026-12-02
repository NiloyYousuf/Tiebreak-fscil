#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_SENSITIVITY_DIR:-${ROOT_DIR}/experiments/tiebreak_operating_sensitivity_20260811}
CODE_DIR=${TIEBREAK_SENSITIVITY_CODE_DIR:-${RUN_DIR}/code_v1}
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_multishot_20260811}
SOURCE_DIR=${SHOT_DIR}/derived/k5
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
EXPECTED_MOUNT=${TIEBREAK_EXPECTED_MOUNT:-${WORK_ROOT}/data}
EXPECTED_FSTYPE=${TIEBREAK_EXPECTED_FSTYPE:-ext4}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == "${EXPECTED_MOUNT}" ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == "${EXPECTED_FSTYPE}" ]]
test "$(find "${SOURCE_DIR}" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 18
mkdir -p "${RUN_DIR}/operating" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

"${PYTHON_BIN}" "${CODE_DIR}/build_operating_sensitivity.py" \
  --source-dir "${SOURCE_DIR}" --out-dir "${RUN_DIR}/operating" \
  >"${RUN_DIR}/logs/build_operating.log" 2>&1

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
    and int(payload.get("shots", -1)) == 5
    and int(payload.get("operating_shots", -1)) == 5
    and payload.get("variant") == sys.argv[3]
    and payload.get("integrity", {}).get("all_pass") is True
    and payload.get("integrity", {}).get("final_method_revision")
        == "final-repaired-isotropic-prior-stable-ties-v2"
    and len(payload.get("integrity", {}).get("support_manifests", [])) == 20
)
raise SystemExit(0 if ok else 1)
PY
}

settings=(k002 k005 k010 k015 k020 k030 k040 kall \
  e000 e025 e050 e075 e100 e125 e150 e200)
datasets=(cifar100 cub200 miniimagenet)
for setting in "${settings[@]}"; do
  mkdir -p "${RUN_DIR}/results/${setting}"
  for dataset in "${datasets[@]}"; do
    result="${RUN_DIR}/results/${setting}/${dataset}.json"
    if complete_result "${result}" "${dataset}"; then
      printf 'validated result; skipping %s/%s\n' "${setting}" "${dataset}"
      continue
    fi
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" --variant "${VARIANT}" "${dataset}" \
      --shots 5 --support-map-dir "${SUPPORT_DIR}" \
      --operating-dir "${RUN_DIR}/operating/${setting}" --out "${result}" \
      >"${RUN_DIR}/logs/eval_${setting}_${dataset}.log" 2>&1
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_operating_sensitivity.py" \
  --run-dir "${RUN_DIR}" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/operating/*/*.json >"${RUN_DIR}/OPERATING_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
