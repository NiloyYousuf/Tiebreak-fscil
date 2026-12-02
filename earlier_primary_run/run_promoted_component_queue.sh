#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
UPGRADE_DIR=${TIEBREAK_UPGRADE_DIR:-${ROOT_DIR}/experiments/tiebreak_upgrade_20260813}
RUN_DIR=${TIEBREAK_COMPONENT_DIR:-${ROOT_DIR}/experiments/tiebreak_promoted_components_20260813}
SOURCE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=${RUN_DIR}/code_v1
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${UPGRADE_DIR}/support_maps_seed21_40
OPERATING_DIR=${UPGRADE_DIR}/derived
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
test -d "${UPGRADE_DIR}/code_v1"
test -d "${SUPPORT_DIR}"
test -d "${OPERATING_DIR}"
test -f "${SOURCE_DIR}/analyze_design_multiscore.py"

mapfile -t gpu_pids < <(
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | sed '/^[[:space:]]*$/d'
)
if ((${#gpu_pids[@]})); then
  printf 'GPU already has compute processes; no process was signaled: %s\n' \
    "${gpu_pids[*]}" >&2
  exit 3
fi

mkdir -p "${CODE_DIR}" "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
cp -a -- "${UPGRADE_DIR}/code_v1/." "${CODE_DIR}/"
cp -- "${SOURCE_DIR}/analyze_design_multiscore.py" \
  "${CODE_DIR}/analyze_design_multiscore.py"

variants=(
  canonical
  pooled_predictive_t
  support_selected_semantic
  support_selected_semantic_predictive_t
)
variant_csv=$(IFS=,; printf '%s' "${variants[*]}")
datasets=(cifar100 cub200 miniimagenet)

for dataset in "${datasets[@]}"; do
  for variant in "${variants[@]}"; do
    artifact="${OPERATING_DIR}/${dataset}_bimc_ens_${variant}.json"
    "${PYTHON_BIN}" - "${artifact}" "${dataset}" "${variant}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
record = json.loads(path.read_text())
valid = (
    record.get("schema") == "tiebreak_design-multiscore-derivation-v1"
    and record.get("dataset") == sys.argv[2]
    and record.get("anchor") == "bimc_ens"
    and record.get("variant") == sys.argv[3]
    and int(record.get("shots", -1)) == 5
    and set(record.get("public_config", {})) == {"K", "eta"}
    and record.get("anchor_parameters_selected") is False
)
raise SystemExit(0 if valid else 1)
PY
  done
done

"${PYTHON_BIN}" - "${SUPPORT_DIR}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text())
valid = (
    summary.get("schema") == "ojcs-support-map-campaign-v2"
    and summary.get("datasets") == ["cifar100", "cub200", "miniimagenet"]
    and summary.get("shots") == [5]
    and summary.get("seeds") == list(range(21, 41))
    and summary.get("all_reconstruction_errors_within_1e-5") is True
    and len(summary.get("runs", [])) == 60
)
raise SystemExit(0 if valid else 1)
PY

on_error() {
  status=$?
  printf '%s status=%d\n' "$(date --iso-8601=seconds)" "${status}" \
    >"${RUN_DIR}/FAILED"
  exit "${status}"
}
trap on_error ERR
printf '%s\n' "$(date --iso-8601=seconds)" >"${RUN_DIR}/STARTED"

for dataset in "${datasets[@]}"; do
  result="${RUN_DIR}/results/${dataset}.json"
  "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
    --seeds 21-40 --shots 5 --anchors bimc_ens \
    --variants "${variant_csv}" --operating-dir "${OPERATING_DIR}" \
    --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_design_multiscore.py" \
  --input-dir "${RUN_DIR}/results" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  --shots 5 --seeds 21-40 --anchors bimc_ens --variants "${variant_csv}" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

(
  cd "${RUN_DIR}"
  find code_v1 -type f -print0 | sort -z | xargs -0 sha256sum >CODE_SHA256SUMS
  find results analysis -type f -print0 | sort -z | xargs -0 sha256sum \
    >RESULT_SHA256SUMS
)
printf '%s\n' "$(date --iso-8601=seconds)" >"${RUN_DIR}/COMPLETE"
printf 'complete: %s\n' "${RUN_DIR}"
