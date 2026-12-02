#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_BOUNDING_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_bounding_multishot_20260813}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

mount_point=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
mount_type=$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")
[[ "${mount_point}" == ${WORK_ROOT}/data && "${mount_type}" == ext4 ]]
test -x "${PYTHON_BIN}"
for source in compact_tiebreak.py design_tiebreak.py derive_design_multiscore.py \
  run_design_multiscore.py analyze_design_multiscore.py; do
  test -f "${CODE_DIR}/${source}"
done
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k*_seed*.json' | wc -l)" -eq 360
mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest test_design_tiebreak.py -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_design-multiscore-derivation-v1"
    and d.get("dataset")==sys.argv[2] and d.get("anchor")=="bimc_ens"
    and d.get("variant")==sys.argv[3] and int(d.get("shots",-1))==int(sys.argv[4])
    and set(d.get("public_config",{}))=={"K","eta"}
    and d.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True)
raise SystemExit(0 if ok else 1)
PY
}

for shots in 10 20; do
  mkdir -p "${RUN_DIR}/derived/k${shots}" "${RUN_DIR}/results/k${shots}" \
    "${RUN_DIR}/analysis/k${shots}"
  for dataset in cifar100 cub200 miniimagenet; do
    for variant in canonical pooled_raw; do
      artifact="${RUN_DIR}/derived/k${shots}/${dataset}_bimc_ens_${variant}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${variant}" "${shots}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
          "${dataset}" bimc_ens "${variant}" --shots "${shots}" --out "${artifact}" \
          >"${RUN_DIR}/logs/derive_k${shots}_${dataset}_${variant}.log" 2>&1
      fi
    done
  done
done

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
expected={"anchor_bimc_ens", "tiebreak_bimc_ens_canonical", "tiebreak_bimc_ens_pooled_raw"}
ok=(d.get("schema")=="tiebreak_design-multiscore-exact-eval-v1"
    and int(d.get("shots",-1))==int(sys.argv[2])
    and d.get("completed_seeds")==list(range(1,21))
    and d.get("selected_anchors")==["bimc_ens"]
    and d.get("selected_variants")==["canonical","pooled_raw"]
    and set(d.get("arms",{}))==expected
    and d.get("integrity",{}).get("all_pass") is True
    and len(d.get("integrity",{}).get("support_manifests",[]))==20)
raise SystemExit(0 if ok else 1)
PY
}

for shots in 10 20; do
  for dataset in cifar100 cub200 miniimagenet; do
    result="${RUN_DIR}/results/k${shots}/${dataset}.json"
    if ! complete_result "${result}" "${shots}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
        --shots "${shots}" --anchors bimc_ens --variants canonical,pooled_raw \
        --operating-dir "${RUN_DIR}/derived/k${shots}" \
        --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
        >"${RUN_DIR}/logs/eval_k${shots}_${dataset}.log" 2>&1
    fi
  done
  "${PYTHON_BIN}" "${CODE_DIR}/analyze_design_multiscore.py" \
    --input-dir "${RUN_DIR}/results/k${shots}" \
    --out "${RUN_DIR}/analysis/k${shots}/analysis.json" \
    --markdown "${RUN_DIR}/analysis/k${shots}/RESULTS.md" \
    --shots "${shots}" --anchors bimc_ens --variants canonical,pooled_raw \
    >"${RUN_DIR}/logs/analysis_k${shots}.log" 2>&1
done

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/k*/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/k*/*.json "${RUN_DIR}"/analysis/k*/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
date -Is >"${RUN_DIR}/COMPLETED"
