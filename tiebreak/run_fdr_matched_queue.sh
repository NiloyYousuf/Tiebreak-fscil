#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${VENUE_FDR_RUN_DIR:-${ROOT_DIR}/experiments/tiebreak_fdr_20260812}
CODE_DIR=${RUN_DIR}/code_v1
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${VENUE_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
export BIMC_ROOT=${ROOT_DIR}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH=${RUN_DIR}/vendor:${CODE_DIR}:${PYTHONPATH:-}

mount_point=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
mount_type=$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")
[[ "${mount_point}" == ${WORK_ROOT}/data && "${mount_type}" == ext4 ]]
test -x "${PYTHON_BIN}"
test -d "${SUPPORT_DIR}"
test -d "${RUN_DIR}/vendor/nltk"
for source in build_fdr_assets.py fdr_anchor.py derive_multiscore_compact.py \
  run_exact_multiscore.py compact_tiebreak.py multiscore_anchors.py arms.py core.py \
  derive.py run_exact_bimc_eval.py analyze_fdr_multishot.py; do
  test -f "${CODE_DIR}/${source}"
done

mkdir -p "${RUN_DIR}/assets" "${RUN_DIR}/derived" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_*.py' -v \
  >"${RUN_DIR}/logs/unit_tests.log" 2>&1

description_path() {
  case "$1" in
    cifar100) printf '%s\n' "${ROOT_DIR}/description/cifar100_prompts_full.json" ;;
    cub200) printf '%s\n' "${ROOT_DIR}/description/modified_cub200_output.json" ;;
    miniimagenet) printf '%s\n' "${ROOT_DIR}/description/modified_miniimagent_output_final.json" ;;
    *) return 2 ;;
  esac
}

valid_asset() {
  "${PYTHON_BIN}" - "$1" "$2" <<'PY' >/dev/null 2>&1
import sys, torch
path, dataset = sys.argv[1:]
p = torch.load(path, map_location="cpu", weights_only=False)
assert p["schema"] == "venue-fdr-matched-assets-v1"
assert p["dataset"] == dataset
assert p["reconstruction_status"] == "matched_not_source_parity"
assert p["audit"]["all_classes_have_keywords"] is True
PY
}

valid_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY' >/dev/null 2>&1
import json, sys
path, dataset, shots = sys.argv[1], sys.argv[2], int(sys.argv[3])
p = json.load(open(path))
assert p["schema"] == "tiebreak_compact-multiscore-derivation-v1"
assert p["dataset"] == dataset and p["anchor"] == "fdr"
assert p["shots"] == shots and set(p["public_config"]) == {"K", "eta"}
assert p["anchor_parameters_selected"] is False
assert p["fdr_asset_sha256"]
assert p["isolation_audit"]["all_pseudo_sessions_included"] is True
PY
}

valid_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY' >/dev/null 2>&1
import json, sys
path, dataset, shots = sys.argv[1], sys.argv[2], int(sys.argv[3])
p = json.load(open(path))
assert p["schema"] == "tiebreak_compact-multiscore-exact-eval-v1"
assert p["dataset"] == dataset and p["shots"] == shots
assert p["completed_seeds"] == list(range(1, 21))
assert set(p["arms"]) == {"anchor_fdr", "tiebreak_fdr"}
assert p["integrity"]["all_pass"] is True
assert p["integrity"]["fdr_asset_valid"] is True
PY
}

for dataset in cifar100 cub200 miniimagenet; do
  asset="${RUN_DIR}/assets/${dataset}.pt"
  description=$(description_path "${dataset}")
  test -f "${description}"
  if ! valid_asset "${asset}" "${dataset}"; then
    "${PYTHON_BIN}" "${CODE_DIR}/build_fdr_assets.py" "${dataset}" \
      --description-json "${description}" \
      --out "${asset}" \
      --top-q 50 --top-r 50 --alpha 0.5 --softmax-temperature 16 \
      >"${RUN_DIR}/logs/asset_${dataset}.log" 2>&1
  fi
done

for shots in 1 5 10 20; do
  for dataset in cifar100 cub200 miniimagenet; do
    asset="${RUN_DIR}/assets/${dataset}.pt"
    derived_dir="${RUN_DIR}/derived/k${shots}"
    result_dir="${RUN_DIR}/results/k${shots}"
    mkdir -p "${derived_dir}" "${result_dir}"
    derivation="${derived_dir}/${dataset}_fdr.json"
    result="${result_dir}/${dataset}.json"

    if ! valid_derivation "${derivation}" "${dataset}" "${shots}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        "${dataset}" fdr --shots "${shots}" --fdr-asset "${asset}" \
        --out "${derivation}" \
        >"${RUN_DIR}/logs/derive_${dataset}_k${shots}.log" 2>&1
    fi

    if ! valid_result "${result}" "${dataset}" "${shots}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --anchors fdr --shots "${shots}" --seeds 1-20 \
        --fdr-asset "${asset}" --operating-dir "${derived_dir}" \
        --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
        >"${RUN_DIR}/logs/eval_${dataset}_k${shots}.log" 2>&1
    fi
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_fdr_multishot.py" \
  --run-dir "${RUN_DIR}" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/assets/*.pt >"${RUN_DIR}/ASSET_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/k*/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/k*/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
date --iso-8601=seconds >"${RUN_DIR}/COMPLETED_AT.txt"
