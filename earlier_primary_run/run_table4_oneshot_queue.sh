#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_TABLE4_ONESHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_table4_oneshot_20260813}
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
mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest test_design_tiebreak.py -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_design-multiscore-derivation-v1"
    and d.get("dataset")==sys.argv[2] and d.get("anchor")=="bimc_ens"
    and d.get("variant")==sys.argv[3] and int(d.get("shots",-1))==1
    and set(d.get("public_config",{}))=={"K","eta"}
    and d.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True)
raise SystemExit(0 if ok else 1)
PY
}

variants=(canonical cosine heteroscedastic_raw heteroscedastic)
for dataset in cifar100 cub200 miniimagenet; do
  for variant in "${variants[@]}"; do
    artifact="${RUN_DIR}/derived/${dataset}_bimc_ens_${variant}.json"
    if ! complete_derivation "${artifact}" "${dataset}" "${variant}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
        "${dataset}" bimc_ens "${variant}" --shots 1 --out "${artifact}" \
        >"${RUN_DIR}/logs/derive_${dataset}_bimc_ens_${variant}.log" 2>&1
    fi
  done
done

complete_result() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
expected_arms={"anchor_bimc_ens", "tiebreak_bimc_ens_canonical", "tiebreak_bimc_ens_cosine",
               "tiebreak_bimc_ens_heteroscedastic_raw", "tiebreak_bimc_ens_heteroscedastic"}
ok=(d.get("schema")=="tiebreak_design-multiscore-exact-eval-v1"
    and int(d.get("shots",-1))==1
    and d.get("completed_seeds")==list(range(1,21))
    and d.get("selected_anchors")==["bimc_ens"]
    and d.get("selected_variants")==["canonical","cosine","heteroscedastic_raw","heteroscedastic"]
    and set(d.get("arms",{}))==expected_arms
    and d.get("integrity",{}).get("all_pass") is True
    and len(d.get("integrity",{}).get("support_manifests",[]))==20)
raise SystemExit(0 if ok else 1)
PY
}

for dataset in cifar100 cub200 miniimagenet; do
  result="${RUN_DIR}/results/${dataset}.json"
  if ! complete_result "${result}"; then
    "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
      --shots 1 --anchors bimc_ens \
      --variants canonical,cosine,heteroscedastic_raw,heteroscedastic \
      --operating-dir "${RUN_DIR}/derived" --support-map-dir "${SUPPORT_DIR}" \
      --out "${result}" >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
  fi
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_design_multiscore.py" \
  --input-dir "${RUN_DIR}/results" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" --shots 1 --anchors bimc_ens \
  --variants canonical,cosine,heteroscedastic_raw,heteroscedastic \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
date -Is >"${RUN_DIR}/COMPLETED"
