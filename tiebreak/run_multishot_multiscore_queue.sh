#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_multishot_20260811}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

mount_point=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
mount_type=$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")
[[ "${mount_point}" == ${WORK_ROOT}/data && "${mount_type}" == ext4 ]]
test -x "${PYTHON_BIN}"
for source in compact_tiebreak.py derive_compact_exact.py derive_multiscore_compact.py \
  multiscore_anchors.py run_exact_multiscore.py analyze_multishot_multiscore.py; do
  test -f "${CODE_DIR}/${source}"
done
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k*_seed*.json' | wc -l)" -eq 360

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results/fixed5" \
  "${RUN_DIR}/results/rederived" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset")==sys.argv[2] and d.get("anchor")==sys.argv[3]
    and int(d.get("shots",-1))==int(sys.argv[4])
    and set(d.get("public_config",{}))=={"K","eta"}
    and d.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True)
raise SystemExit(0 if ok else 1)
PY
}

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-exact-eval-v1"
    and d.get("completed_seeds")==list(range(1,21))
    and int(d.get("shots",-1))==int(sys.argv[2])
    and int(d.get("operating_shots",-1))==int(sys.argv[3])
    and d.get("integrity",{}).get("all_pass") is True
    and len(d.get("integrity",{}).get("support_manifests",[]))==20)
raise SystemExit(0 if ok else 1)
PY
}

for shots in 1 3 5 10 15 20; do
  mkdir -p "${RUN_DIR}/derived/k${shots}"
  for dataset in cifar100 cub200 miniimagenet; do
    for anchor in clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens; do
      artifact="${RUN_DIR}/derived/k${shots}/${dataset}_${anchor}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
          "${dataset}" "${anchor}" --shots "${shots}" --out "${artifact}" \
          >"${RUN_DIR}/logs/derive_k${shots}_${dataset}_${anchor}.log" 2>&1
      fi
    done
  done
done

for shots in 1 3 5 10 15 20; do
  mkdir -p "${RUN_DIR}/results/rederived/k${shots}" \
    "${RUN_DIR}/results/fixed5/k${shots}"
  for dataset in cifar100 cub200 miniimagenet; do
    rederived="${RUN_DIR}/results/rederived/k${shots}/${dataset}.json"
    if ! complete_result "${rederived}" "${shots}" "${shots}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --shots "${shots}" --support-map-dir "${SUPPORT_DIR}" \
        --operating-dir "${RUN_DIR}/derived/k${shots}" --out "${rederived}" \
        >"${RUN_DIR}/logs/eval_rederived_k${shots}_${dataset}.log" 2>&1
    fi
    fixed="${RUN_DIR}/results/fixed5/k${shots}/${dataset}.json"
    if ! complete_result "${fixed}" "${shots}" 5; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --shots "${shots}" --support-map-dir "${SUPPORT_DIR}" \
        --operating-dir "${RUN_DIR}/derived/k5" --out "${fixed}" \
        >"${RUN_DIR}/logs/eval_fixed5_k${shots}_${dataset}.log" 2>&1
    fi
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_multishot_multiscore.py" \
  --run-dir "${RUN_DIR}" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/k*/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*/k*/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
