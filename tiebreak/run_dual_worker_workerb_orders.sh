#!/usr/bin/env bash
set -Eeuo pipefail

# Portable novel-order stage for the workerb worker.  The canonical runner guards
# the workera mount literally; this wrapper preserves its experiment commands while
# validating workerb's newVolume mount explicitly.
SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
CODE_DIR=${RUN_ROOT}/code
RUN_DIR=${TIEBREAK_ORDER_DIR:-${RUN_ROOT}/novel_orders}
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${RUN_ROOT}/multishot}
OPERATING_DIR=${SHOT_DIR}/derived/k5
CLEAN_DIR=${SHOT_DIR}/results/rederived/k5
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
VARIANT=${TIEBREAK_VARIANT:-repaired}
EXPECTED_MOUNT=${TIEBREAK_EXPECTED_MOUNT:-${WORK_ROOT}/newVolume}
EXPECTED_FSTYPE=${TIEBREAK_EXPECTED_FSTYPE:-fuseblk}

export BIMC_ROOT=${SOURCE_ROOT}
failed_marker=${RUN_DIR}/FAILED
complete_marker=${RUN_DIR}/COMPLETE
mkdir -p "${RUN_DIR}/orders" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
rm -f -- "${failed_marker}" "${complete_marker}"
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${failed_marker}"; exit "${status}"' ERR

[[ "$(findmnt -n -o TARGET -T "${SOURCE_ROOT}")" == "${EXPECTED_MOUNT}" ]]
[[ "$(findmnt -n -o FSTYPE -T "${SOURCE_ROOT}")" == "${EXPECTED_FSTYPE}" ]]
test -x "${PYTHON_BIN}"
test "$(find "${OPERATING_DIR}" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 18
test "$(find "${CLEAN_DIR}" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 3

"${PYTHON_BIN}" "${CODE_DIR}/prepare_novel_orders.py" \
  --support-dir "${SUPPORT_DIR}" --out-dir "${RUN_DIR}/orders" --alternatives 10 \
  >"${RUN_DIR}/logs/prepare.log" 2>&1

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
)
raise SystemExit(0 if ok else 1)
PY
}

for dataset in cifar100 cub200 miniimagenet; do
  for order_id in $(seq -w 0 10); do
    manifest=${RUN_DIR}/orders/${dataset}_order${order_id}.json
    result=${RUN_DIR}/results/${dataset}_order${order_id}.json
    if complete_result "${result}" "${dataset}"; then
      printf 'validated result; skipping %s order %s\n' "${dataset}" "${order_id}"
      continue
    fi
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
      --variant "${VARIANT}" --shots 5 --support-map-dir "${SUPPORT_DIR}" \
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
printf 'completed=%s\n' "$(date --iso-8601=seconds)" >"${complete_marker}"
trap - ERR
rm -f -- "${failed_marker}"

