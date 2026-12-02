#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_DESIGN_DIR:-${ROOT_DIR}/experiments/tiebreak_design_20260811}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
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
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_design-multiscore-derivation-v1"
    and d.get("dataset")==sys.argv[2] and d.get("anchor")==sys.argv[3]
    and d.get("variant")==sys.argv[4] and int(d.get("shots",-1))==5
    and set(d.get("public_config",{}))=={"K","eta"}
    and d.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True)
raise SystemExit(0 if ok else 1)
PY
}

variants=(canonical cosine heteroscedastic heteroscedastic_raw pooled_raw \
  global_lda student_t unit_axis forward_axis reverse_axis directed_mean_axis \
  class_name_axis all_pairs)
for dataset in cifar100 cub200 miniimagenet; do
  for anchor in clip_zeroshot cosine_ncm bimc_ens; do
    for variant in "${variants[@]}"; do
      artifact="${RUN_DIR}/derived/${dataset}_${anchor}_${variant}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${variant}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
          "${dataset}" "${anchor}" "${variant}" --shots 5 --out "${artifact}" \
          >"${RUN_DIR}/logs/derive_${dataset}_${anchor}_${variant}.log" 2>&1
      fi
    done
  done
done

complete_result() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_design-multiscore-exact-eval-v1"
    and d.get("completed_seeds")==list(range(1,21))
    and d.get("integrity",{}).get("all_pass") is True)
raise SystemExit(0 if ok else 1)
PY
}

for dataset in cifar100 cub200 miniimagenet; do
  result="${RUN_DIR}/results/${dataset}.json"
  if ! complete_result "${result}"; then
    "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
      --operating-dir "${RUN_DIR}/derived" --support-map-dir "${SUPPORT_DIR}" \
      --out "${result}" >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
  fi
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_design_multiscore.py" \
  --input-dir "${RUN_DIR}/results" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
