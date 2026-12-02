#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_MEMBER_ALL_DIR:-${ROOT_DIR}/experiments/tiebreak_prompt_members_all_datasets_20260812}
CODE_DIR=${RUN_DIR}/code_v2
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/tiebreak_hycal_20260811/support_maps_k5}
REFERENCE=${TIEBREAK_CANONICAL_ANALYSIS:-${RUN_DIR}/reference/canonical_analysis.json}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
MEMBER_ROOT=${ROOT_DIR}/external_prompts/canonical_legacy/cache
EXPECTED_MOUNT=${TIEBREAK_EXPECTED_MOUNT:-${WORK_ROOT}/newVolume}
SAFE_RUN_PREFIX=${TIEBREAK_SAFE_RUN_PREFIX:-${ROOT_DIR}/experiments}
export BIMC_ROOT=${ROOT_DIR}
export CUDA_VISIBLE_DEVICES=0

mount_target=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
[[ -n "${mount_target}" && "${mount_target}" == "${EXPECTED_MOUNT}" ]]
case "${RUN_DIR}" in
  "${SAFE_RUN_PREFIX}"/*) ;;
  *) printf 'unsafe run directory: %s\n' "${RUN_DIR}" >&2; exit 1 ;;
esac
test -x "${PYTHON_BIN}"
test -f "${REFERENCE}"
test -d "${SUPPORT_DIR}"
for source in arms.py backbone_bundle.py compact_tiebreak.py core.py derive.py \
  derive_compact_exact.py derive_multiscore_compact.py hycal.py \
  multiscore_anchors.py run_exact_bimc_eval.py run_exact_multiscore.py \
  analyze_exact_multiscore.py build_canonical_pair_member_subsets.py \
  analyze_pair_member_bimc_ens_all_datasets.py; do
  test -f "${CODE_DIR}/${source}"
done
mkdir -p "${RUN_DIR}/pairs" "${RUN_DIR}/derived" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

failed_marker=${RUN_DIR}/FAILED
complete_marker=${RUN_DIR}/COMPLETE
for marker in "${failed_marker}" "${complete_marker}"; do
  [[ ! -e "${marker}" || -f "${marker}" ]]
  rm -f -- "${marker}"
done
trap 'status=$?; printf "exit=%d time=%s\n" "${status}" "$(date --iso-8601=seconds)" >"${failed_marker}"; exit "${status}"' ERR

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("schema") == "tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset") == sys.argv[2]
    and d.get("anchor") == "bimc_ens"
    and d.get("shots") == 5
    and d.get("variant") == sys.argv[4]
    and pathlib.Path(d.get("pair_cache", "")).resolve() == pathlib.Path(sys.argv[3]).resolve()
    and d.get("backbone_bundle") is None
    and set(d.get("public_config", {})) == {"K", "eta"}
    and d.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
)
raise SystemExit(0 if ok else 1)
PY
}

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("schema") == "tiebreak_compact-multiscore-exact-eval-v1"
    and d.get("dataset") == sys.argv[2]
    and d.get("shots") == 5
    and d.get("completed_seeds") == list(range(1, 21))
    and d.get("variant") == sys.argv[4]
    and d.get("integrity", {}).get("all_pass") is True
    and d.get("prompt_member_sensitivity") is True
    and d.get("backbone_bundle") is None
    and pathlib.Path(d.get("pair_cache", "")).resolve() == pathlib.Path(sys.argv[3]).resolve()
    and set(d.get("arms", {})) == {"anchor_bimc_ens", "tiebreak_bimc_ens"}
)
raise SystemExit(0 if ok else 1)
PY
}

datasets=(cifar100 cub200 miniimagenet)
subsets=(m1 m2 m3 m12 m13 m23 m123)

for dataset in "${datasets[@]}"; do
  member_cache=${MEMBER_ROOT}/${dataset}_pair_members_vitb16.pt
  full_pair_cache=${MEMBER_ROOT}/${dataset}_pair_proto_vitb16.pt
  test -f "${member_cache}"
  test -f "${full_pair_cache}"
  mkdir -p "${RUN_DIR}/pairs/${dataset}"
  "${PYTHON_BIN}" "${CODE_DIR}/build_canonical_pair_member_subsets.py" \
    "${dataset}" --member-cache "${member_cache}" \
    --full-pair-cache "${full_pair_cache}" \
    --out-dir "${RUN_DIR}/pairs/${dataset}" \
    >"${RUN_DIR}/logs/build_${dataset}_subsets.log" 2>&1

  for subset in "${subsets[@]}"; do
    pair=${RUN_DIR}/pairs/${dataset}/${subset}.pt
    operating_dir=${RUN_DIR}/derived/${dataset}/${subset}
    artifact=${operating_dir}/${dataset}_bimc_ens.json
    result_dir=${RUN_DIR}/results/${dataset}
    result=${result_dir}/${subset}.json
    mkdir -p "${operating_dir}" "${result_dir}"
    if ! complete_derivation "${artifact}" "${dataset}" "${pair}" "${VARIANT}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        "${dataset}" bimc_ens --shots 5 --pair-cache "${pair}" \
        --variant "${VARIANT}" \
        --out "${artifact}" \
        >"${RUN_DIR}/logs/derive_${dataset}_${subset}.log" 2>&1
    fi
    if ! complete_result "${result}" "${dataset}" "${pair}" "${VARIANT}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --variant "${VARIANT}" \
        --anchors bimc_ens --shots 5 --support-map-dir "${SUPPORT_DIR}" \
        --pair-cache "${pair}" --operating-dir "${operating_dir}" \
        --out "${result}" \
        >"${RUN_DIR}/logs/eval_${dataset}_${subset}.log" 2>&1
    fi
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_pair_member_bimc_ens_all_datasets.py" \
  --run-dir "${RUN_DIR}" --canonical-analysis "${REFERENCE}" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

find "${CODE_DIR}" -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' \) -print0 \
  | sort -z | xargs -0 sha256sum >"${RUN_DIR}/CODE_SHA256SUMS"
find "${RUN_DIR}/pairs" -type f -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/PAIR_SHA256SUMS"
find "${RUN_DIR}/derived" -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/DERIVATION_SHA256SUMS"
find "${RUN_DIR}/results" -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
sha256sum "${RUN_DIR}/analysis/analysis.json" "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/ANALYSIS_SHA256SUMS"
printf "completed=%s\n" "$(date --iso-8601=seconds)" >"${complete_marker}"
trap - ERR
rm -f "${failed_marker}"
printf "complete: %s\n" "${RUN_DIR}"
