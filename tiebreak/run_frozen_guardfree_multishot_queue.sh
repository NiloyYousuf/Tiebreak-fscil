#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:?BIMC_ROOT is required}
RUN_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_final_guardfree_multishot_20260816}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:?TIEBREAK_PYTHON is required}
FINAL_VARIANT=failure2_semantic_soft
export BIMC_ROOT=${ROOT_DIR}

case "${RUN_DIR}" in
  "${ROOT_DIR}"/experiments/tiebreak_final_guardfree_multishot_20260816) ;;
  *) printf 'unexpected run directory: %s\n' "${RUN_DIR}" >&2; exit 64 ;;
esac
test -x "${PYTHON_BIN}"
test -d "${CODE_DIR}"
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k*_seed*.json' | wc -l)" -eq 360
for source in design_tiebreak.py derive_multiscore_compact.py run_exact_multiscore.py \
  analyze_multishot_multiscore.py submitted_tiebreak.py test_submitted_tiebreak.py; do
  test -f "${CODE_DIR}/${source}"
done
if test -f "${RUN_DIR}/COMPLETE"; then
  printf 'already complete: %s\n' "${RUN_DIR}"
  exit 0
fi

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results/fixed5" \
  "${RUN_DIR}/results/rederived" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
date --iso-8601=seconds >"${RUN_DIR}/STARTED"
printf '%s\n' "${FINAL_VARIANT}" >"${RUN_DIR}/FROZEN_VARIANT"

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest discover -s . -p 'test_*.py'
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" "${FINAL_VARIANT}" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset")==sys.argv[2] and d.get("anchor")==sys.argv[3]
    and int(d.get("shots",-1))==int(sys.argv[4])
    and d.get("variant")==sys.argv[5]
    and set(d.get("public_config",{}))=={"K","eta"}
    and d.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True)
raise SystemExit(0 if ok else 1)
PY
}

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "${FINAL_VARIANT}" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-exact-eval-v1"
    and d.get("completed_seeds")==list(range(1,21))
    and int(d.get("shots",-1))==int(sys.argv[2])
    and int(d.get("operating_shots",-1))==int(sys.argv[3])
    and d.get("variant")==sys.argv[4]
    and d.get("integrity",{}).get("all_pass") is True
    and len(d.get("integrity",{}).get("support_manifests",[]))==20)
raise SystemExit(0 if ok else 1)
PY
}

cd "${CODE_DIR}"
for shots in 1 3 5 10 15 20; do
  mkdir -p "${RUN_DIR}/derived/k${shots}"
  for dataset in cifar100 cub200 miniimagenet; do
    for anchor in clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens; do
      artifact="${RUN_DIR}/derived/k${shots}/${dataset}_${anchor}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        "${PYTHON_BIN}" derive_multiscore_compact.py "${dataset}" "${anchor}" \
          --shots "${shots}" --variant "${FINAL_VARIANT}" --out "${artifact}" \
          >"${RUN_DIR}/logs/derive_k${shots}_${dataset}_${anchor}.log" 2>&1
      fi
    done
  done
done

for shots in 1 3 5 10 15 20; do
  mkdir -p "${RUN_DIR}/results/rederived/k${shots}" "${RUN_DIR}/results/fixed5/k${shots}"
  for dataset in cifar100 cub200 miniimagenet; do
    rederived="${RUN_DIR}/results/rederived/k${shots}/${dataset}.json"
    if ! complete_result "${rederived}" "${shots}" "${shots}"; then
      "${PYTHON_BIN}" run_exact_multiscore.py "${dataset}" \
        --shots "${shots}" --variant "${FINAL_VARIANT}" \
        --support-map-dir "${SUPPORT_DIR}" --operating-dir "${RUN_DIR}/derived/k${shots}" \
        --out "${rederived}" >"${RUN_DIR}/logs/eval_rederived_k${shots}_${dataset}.log" 2>&1
    fi
    fixed="${RUN_DIR}/results/fixed5/k${shots}/${dataset}.json"
    if ! complete_result "${fixed}" "${shots}" 5; then
      "${PYTHON_BIN}" run_exact_multiscore.py "${dataset}" \
        --shots "${shots}" --variant "${FINAL_VARIANT}" \
        --support-map-dir "${SUPPORT_DIR}" --operating-dir "${RUN_DIR}/derived/k5" \
        --out "${fixed}" >"${RUN_DIR}/logs/eval_fixed5_k${shots}_${dataset}.log" 2>&1
    fi
  done
done

"${PYTHON_BIN}" analyze_multishot_multiscore.py --run-dir "${RUN_DIR}" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" >"${RUN_DIR}/logs/analysis.log" 2>&1
sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/k*/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*/k*/*.json "${RUN_DIR}"/analysis/* >"${RUN_DIR}/RESULT_SHA256SUMS"
date --iso-8601=seconds >"${RUN_DIR}/COMPLETE"

