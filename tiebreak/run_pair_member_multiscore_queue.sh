#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_MEMBER_DIR:-${ROOT_DIR}/experiments/tiebreak_prompt_members_20260811}
CODE_DIR=${RUN_DIR}/code_v1
BACKBONE_DIR=${TIEBREAK_BACKBONE_DIR:-${ROOT_DIR}/experiments/tiebreak_backbones_20260811}
BUNDLE=${BACKBONE_DIR}/bundles/vitb16.pt
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -f "${BUNDLE}"
mkdir -p "${RUN_DIR}/pairs" "${RUN_DIR}/derived" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

"${PYTHON_BIN}" "${CODE_DIR}/build_pair_member_subsets.py" \
  --bundle "${BUNDLE}" --out-dir "${RUN_DIR}/pairs" \
  >"${RUN_DIR}/logs/build_subsets.log" 2>&1

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-derivation-v1"
    and d.get("anchor")==sys.argv[2]
    and pathlib.Path(d.get("pair_cache","")).resolve()==pathlib.Path(sys.argv[3]).resolve()
    and d.get("variant")==sys.argv[4]
    and set(d.get("public_config",{}))=={"K","eta"})
raise SystemExit(0 if ok else 1)
PY
}

subsets=(m1 m2 m3 m12 m13 m23 m123)
anchors=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
for subset in "${subsets[@]}"; do
  pair="${RUN_DIR}/pairs/${subset}.pt"
  mkdir -p "${RUN_DIR}/derived/${subset}"
  for anchor in "${anchors[@]}"; do
    artifact="${RUN_DIR}/derived/${subset}/miniimagenet_${anchor}.json"
    if ! complete_derivation "${artifact}" "${anchor}" "${pair}" "${VARIANT}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        miniimagenet "${anchor}" --shots 5 --backbone-bundle "${BUNDLE}" \
        --pair-cache "${pair}" --variant "${VARIANT}" --out "${artifact}" \
        >"${RUN_DIR}/logs/derive_${subset}_${anchor}.log" 2>&1
    fi
  done
  result="${RUN_DIR}/results/${subset}.json"
  "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" miniimagenet \
    --variant "${VARIANT}" \
    --shots 5 --support-map-dir "${SUPPORT_DIR}" \
    --backbone-bundle "${BUNDLE}" --pair-cache "${pair}" \
    --operating-dir "${RUN_DIR}/derived/${subset}" --out "${result}" \
    >"${RUN_DIR}/logs/eval_${subset}.log" 2>&1
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_pair_member_multiscore.py" \
  --run-dir "${RUN_DIR}" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/pairs/* >"${RUN_DIR}/PAIR_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
