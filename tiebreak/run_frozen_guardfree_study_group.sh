#!/usr/bin/env bash
set -Eeuo pipefail

ROLE=${1:?usage: run_frozen_guardfree_study_group.sh workera|workerb}
ROOT_DIR=${BIMC_ROOT:?BIMC_ROOT is required}
PYTHON_BIN=${TIEBREAK_PYTHON:?TIEBREAK_PYTHON is required}
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
MULTISHOT=${EXP}/tiebreak_final_guardfree_multishot_20260816
FINAL=failure2_semantic_soft
STAMP=20260816
MOUNT_TARGET=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
MOUNT_TYPE=$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")

case "${ROLE}:${ROOT_DIR}:${PYTHON_BIN}" in
  workera:${BIMC_ROOT}:${CONDA_ENV}/bin/python) ;;
  workerb:${BIMC_ROOT}:${CONDA_ENV}/bin/python) ;;
  *) printf 'host identity mismatch: %s %s %s\n' "${ROLE}" "${ROOT_DIR}" "${PYTHON_BIN}" >&2; exit 64 ;;
esac
test -x "${PYTHON_BIN}"
test -d "${SOURCE}"

if [[ "${ROLE}" == workera ]]; then
  STUDIES=(
    "run_backbone_multiscore_queue.sh|TIEBREAK_BACKBONE_DIR|tiebreak_backbones_all_datasets_20260812|independent"
    "run_pair_member_multiscore_queue.sh|TIEBREAK_MEMBER_DIR|tiebreak_prompt_members_20260811|independent"
    "run_fdr_matched_queue.sh|VENUE_FDR_RUN_DIR|tiebreak_fdr_20260812|independent"
    "run_support_corruption_queue.sh|TIEBREAK_CORRUPTION_DIR|tiebreak_support_corruption_20260811|multishot"
    "run_novel_order_queue.sh|TIEBREAK_ORDER_DIR|tiebreak_novel_orders_20260811|multishot"
    "run_selector_stability_queue.sh|TIEBREAK_SELECTOR_DIR|tiebreak_selector_stability_20260811|multishot"
  )
else
  STUDIES=(
    "run_calibration_multiscore_queue.sh|TIEBREAK_CALIBRATION_DIR|tiebreak_calibration_20260811|multishot"
    "run_pair_member_bimc_ens_all_datasets_queue.sh|TIEBREAK_MEMBER_ALL_DIR|tiebreak_prompt_members_all_datasets_20260812|multishot"
    "run_rich_failure_queue.sh|TIEBREAK_FAILURE_DIR|tiebreak_rich_failures_20260811|multishot"
    "run_runtime_invariance_queue.sh|TIEBREAK_RUNTIME_DIR|tiebreak_runtime_invariance_20260811|multishot"
    "run_hycal_queue.sh|VENUE_HYCAL_DIR|tiebreak_hycal_20260811|independent"
    "run_hycal_multishot_table1_queue.sh|VENUE_HYCAL_MULTISHOT_DIR|tiebreak_hycal_multishot_20260812|multishot"
    "run_operating_sensitivity_queue.sh|TIEBREAK_SENSITIVITY_DIR|tiebreak_operating_sensitivity_20260811|multishot"
  )
fi

LOG=${EXP}/tiebreak_final_guardfree_${ROLE}_${STAMP}.log
say() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${LOG}"; }

wait_for_multishot() {
  say "waiting for synchronized final multishot evidence"
  while ! test -f "${MULTISHOT}/COMPLETE"; do sleep 20; done
  if [[ "${ROLE}" == workera ]]; then
    while ! test -f "${MULTISHOT}/SYNCED_FROM_WORKERB"; do sleep 5; done
  fi
  test "$(tr -d '\n' <"${MULTISHOT}/FROZEN_VARIANT")" = "${FINAL}"
  test "$(find "${MULTISHOT}/derived" -type f -name '*.json' | wc -l)" -eq 108
  test "$(find "${MULTISHOT}/results" -type f -name '*.json' | wc -l)" -eq 36
  say "final multishot evidence available"
}

prepare_and_run() {
  local queue=$1 envvar=$2 origin=$3 dependency=$4
  local old=${EXP}/${origin}
  local new=${EXP}/${origin}_final_guardfree_${STAMP}
  if test -f "${new}/COMPLETE"; then say "SKIP ${origin}: complete"; return 0; fi
  if [[ "${dependency}" == multishot ]] && ! test -f "${MULTISHOT}/COMPLETE"; then wait_for_multishot; fi
  test -d "${old}"
  if test -e "${new}"; then
    say "FAIL ${origin}: incomplete destination already exists: ${new}"
    return 65
  fi

  local code_src="" candidate codename base item
  while IFS= read -r candidate; do
    if test -f "${candidate}/${queue}"; then code_src=${candidate}; break; fi
  done < <(find "${old}" -maxdepth 1 -type d -name 'code_v*' -print | sort -rV)
  if test -z "${code_src}" && test -f "${SOURCE}/${queue}"; then code_src=${SOURCE}; fi
  test -n "${code_src}"
  codename=$(basename "${code_src}")
  [[ "${codename}" == code_v* ]] || codename=code_v1

  mkdir -p "${new}/${codename}"
  for item in "${old}"/*; do
    test -e "${item}" || continue
    base=$(basename "${item}")
    case "${base}" in
      derived|results|analysis|logs|code_v*|*.log|COMPLETE|COMPLETED|STARTED|RUNNING|FAILED|ABORTED|*SHA256SUMS|*.lock|*.pid) continue ;;
    esac
    cp -a -- "${item}" "${new}/${base}"
  done
  if [[ "${code_src}" != "${SOURCE}" ]]; then cp -a -- "${code_src}/." "${new}/${codename}/"; fi
  cp -a -- "${SOURCE}/." "${new}/${codename}/"

  "${PYTHON_BIN}" "${SOURCE}/patch_queue_variant.py" "${code_src}/${queue}" \
    --rewrite "tiebreak_multishot_20260811=tiebreak_final_guardfree_multishot_20260816" \
    --rewrite "tiebreak_multishot_upgrade_20260815=tiebreak_final_guardfree_multishot_20260816" \
    --rewrite "${BIMC_ROOT}=${ROOT_DIR}" \
    --rewrite "${BIMC_ROOT}=${ROOT_DIR}" \
    --rewrite "${WORK_ROOT}/data=${MOUNT_TARGET}" \
    --rewrite "${WORK_ROOT}/newVolume=${MOUNT_TARGET}" \
    --rewrite "${CONDA_ENV}/bin/python=${PYTHON_BIN}" \
    --rewrite "${CONDA_ENV}/bin/python=${PYTHON_BIN}" \
    --rewrite "ext4=${MOUNT_TYPE}" \
    --out "${new}/${codename}/${queue}" >>"${LOG}" 2>&1

  say "RUN ${origin}"
  if (
    cd "${new}/${codename}"
    env "${envvar}=${new}" \
      BIMC_ROOT="${ROOT_DIR}" TIEBREAK_VARIANT="${FINAL}" \
      TIEBREAK_PYTHON="${PYTHON_BIN}" VENUE_HYCAL_PYTHON="${PYTHON_BIN}" \
      TIEBREAK_MULTISHOT_DIR="${MULTISHOT}" \
      TIEBREAK_EXPECTED_MOUNT="${MOUNT_TARGET}" \
      TIEBREAK_EXPECTED_FSTYPE="${MOUNT_TYPE}" \
      TIEBREAK_BACKBONE_DIR="${EXP}/tiebreak_backbones_all_datasets_20260812_final_guardfree_${STAMP}" \
      TIEBREAK_RUNTIME_CODE_DIR="${new}/${codename}" \
      TIEBREAK_SENSITIVITY_CODE_DIR="${new}/${codename}" \
      VENUE_HYCAL_SOURCE_RUN="${EXP}/tiebreak_hycal_20260811_final_guardfree_${STAMP}" \
      bash "${queue}"
  ) >"${EXP}/${origin}_final_guardfree_${STAMP}.stdout.log" 2>&1; then
    printf '%s\n' "${ROLE}" >"${new}/HOST"
    printf '%s\n' "${FINAL}" >"${new}/FROZEN_VARIANT"
    date --iso-8601=seconds >"${new}/COMPLETE"
    say "OK ${origin}"
  else
    status=$?
    printf 'exit=%d time=%s\n' "${status}" "$(date --iso-8601=seconds)" >"${new}/FAILED"
    say "FAIL ${origin}: exit ${status}"
    return "${status}"
  fi
}

say "study group start: role=${ROLE}, variant=${FINAL}"
for entry in "${STUDIES[@]}"; do
  IFS='|' read -r queue envvar origin dependency <<<"${entry}"
  prepare_and_run "${queue}" "${envvar}" "${origin}" "${dependency}"
done
date --iso-8601=seconds >"${EXP}/TIEBREAK_FINAL_GUARDFREE_${ROLE}_STUDIES_COMPLETE_${STAMP}"
say "study group complete"
