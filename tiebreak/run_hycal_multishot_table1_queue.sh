#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${VENUE_HYCAL_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_hycal_multishot_20260812}
SOURCE_RUN=${VENUE_HYCAL_SOURCE_RUN:-${ROOT_DIR}/experiments/tiebreak_hycal_20260811}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${RUN_DIR}/support_maps
PYTHON_BIN=${VENUE_HYCAL_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

shots_all=(1 10 20)
datasets=(cifar100 cub200 miniimagenet)

mkdir -p "${RUN_DIR}" "${RUN_DIR}/logs"
exec 9>"${RUN_DIR}/QUEUE.lock"
if ! flock -n 9; then
  echo "another HyCal Table 1 queue already holds ${RUN_DIR}/QUEUE.lock" >&2
  exit 73
fi

failed() {
  status=$?
  printf '%s\texit=%d\n' "$(date --iso-8601=seconds)" "${status}" >"${RUN_DIR}/FAILED"
  exit "${status}"
}
trap failed ERR

progress() {
  printf '%s\t%s\n' "$(date --iso-8601=seconds)" "$1" | tee -a "${RUN_DIR}/progress.tsv"
}

[[ $(findmnt -n -o TARGET -T "${ROOT_DIR}") == ${WORK_ROOT}/newVolume ]]
test -x "${PYTHON_BIN}"
test -d "${SOURCE_RUN}/code_v1"
for source in arms.py backbone_bundle.py compact_tiebreak.py core.py derive.py \
  derive_compact_exact.py derive_multiscore_compact.py hycal.py \
  multiscore_anchors.py run_exact_bimc_eval.py run_exact_multiscore.py \
  analyze_exact_multiscore.py analyze_hycal_multishot.py \
  prepare_support_maps.py test_hycal.py HYCAL_RECONSTRUCTION.md \
  HYCAL_MULTISHOT_TABLE1_PROTOCOL.md; do
  test -f "${CODE_DIR}/${source}"
done
for source in derive_multiscore_compact.py hycal.py multiscore_anchors.py \
  run_exact_multiscore.py; do
  cmp -s "${CODE_DIR}/${source}" "${SOURCE_RUN}/code_v1/${source}"
done

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs" "${SUPPORT_DIR}"
date --iso-8601=seconds >"${RUN_DIR}/RUNNING"
progress "queue-start"

complete_support_maps() {
  "${PYTHON_BIN}" - "${SUPPORT_DIR}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for dataset in ("cifar100", "cub200", "miniimagenet"):
    for shots in (1, 10, 20):
        for seed in range(1, 21):
            path = root / ("support_%s_k%d_seed%d.json" % (dataset, shots, seed))
            if not path.is_file():
                raise SystemExit(1)
            record = json.loads(path.read_text())
            widths = {len(rows) for rows in record.get("support_by_class", {}).values()}
            if (
                record.get("schema") != "ojcs-support-map-v2"
                or record.get("dataset") != dataset
                or int(record.get("shots", -1)) != shots
                or int(record.get("seed", -1)) != seed
                or widths != {shots}
                or float(record.get("reconstruction_error", 1.0)) > 1e-5
            ):
                raise SystemExit(1)
PY
}

if ! complete_support_maps; then
  progress "support-maps-start"
  "${PYTHON_BIN}" "${CODE_DIR}/prepare_support_maps.py" \
    --datasets cifar100,cub200,miniimagenet --shots 1,10,20 --seeds 1-20 \
    --out-dir "${SUPPORT_DIR}" >"${RUN_DIR}/logs/support_maps.log" 2>&1
  complete_support_maps
  progress "support-maps-complete"
else
  progress "support-maps-valid-skip"
fi

"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_hycal.py' -v \
  >"${RUN_DIR}/logs/unit_hycal.log" 2>&1
progress "unit-tests-complete"

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
record = json.loads(path.read_text())
valid = (
    record.get("schema") == "tiebreak_compact-multiscore-derivation-v1"
    and record.get("dataset") == sys.argv[2]
    and record.get("anchor") == "hycal"
    and int(record.get("shots", -1)) == int(sys.argv[3])
    and set(record.get("public_config", {})) == {"K", "eta"}
    and record.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
)
raise SystemExit(0 if valid else 1)
PY
}

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
record = json.loads(path.read_text())
valid = (
    record.get("schema") == "tiebreak_compact-multiscore-exact-eval-v1"
    and record.get("dataset") == sys.argv[2]
    and int(record.get("shots", -1)) == int(sys.argv[3])
    and int(record.get("operating_shots", -1)) == int(sys.argv[3])
    and record.get("completed_seeds") == list(range(1, 21))
    and set(record.get("arms", {})) == {"anchor_hycal", "tiebreak_hycal"}
    and record.get("integrity", {}).get("all_pass") is True
    and len(record.get("integrity", {}).get("support_manifests", [])) == 20
)
raise SystemExit(0 if valid else 1)
PY
}

for shots in "${shots_all[@]}"; do
  mkdir -p "${RUN_DIR}/derived/k${shots}" "${RUN_DIR}/results/k${shots}"
  for dataset in "${datasets[@]}"; do
    artifact="${RUN_DIR}/derived/k${shots}/${dataset}_hycal.json"
    if complete_derivation "${artifact}" "${dataset}" "${shots}"; then
      progress "derive-k${shots}-${dataset}-valid-skip"
    else
      progress "derive-k${shots}-${dataset}-start"
      "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        "${dataset}" hycal --shots "${shots}" --out "${artifact}" \
        >"${RUN_DIR}/logs/derive_k${shots}_${dataset}.log" 2>&1
      complete_derivation "${artifact}" "${dataset}" "${shots}"
      progress "derive-k${shots}-${dataset}-complete"
    fi
  done

  for dataset in "${datasets[@]}"; do
    result="${RUN_DIR}/results/k${shots}/${dataset}.json"
    if complete_result "${result}" "${dataset}" "${shots}"; then
      progress "eval-k${shots}-${dataset}-valid-skip"
    else
      progress "eval-k${shots}-${dataset}-start"
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --anchors hycal --seeds 1-20 --shots "${shots}" \
        --operating-dir "${RUN_DIR}/derived/k${shots}" \
        --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
        >"${RUN_DIR}/logs/eval_k${shots}_${dataset}.log" 2>&1
      complete_result "${result}" "${dataset}" "${shots}"
      progress "eval-k${shots}-${dataset}-complete"
    fi
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_hycal_multishot.py" \
  --run-dir "${RUN_DIR}" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1
progress "analysis-complete"

find "${CODE_DIR}" -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/CODE_SHA256SUMS"
find "${SUPPORT_DIR}" -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/SUPPORT_SHA256SUMS"
find "${RUN_DIR}/derived" -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/DERIVATION_SHA256SUMS"
find "${RUN_DIR}/results" -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
find "${RUN_DIR}/analysis" -type f -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/ANALYSIS_SHA256SUMS"

date --iso-8601=seconds >"${RUN_DIR}/COMPLETED"
rm -f "${RUN_DIR}/FAILED" "${RUN_DIR}/RUNNING"
progress "queue-complete"
