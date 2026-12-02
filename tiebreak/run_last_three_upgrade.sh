#!/bin/bash
# The three sources the main chain could not take.
#
# The bounding studies run through the design harness, which selects arms with
# --variants rather than --variant, so the generic patcher declines them.  Their
# existing arms are unchanged structures and remain valid; what they need is the
# deployed rule added alongside, so the bounded-evidence comparison is made
# against the method the paper actually reports.
set -u

export BIMC_ROOT=${BIMC_ROOT}
PY=${CONDA_ENV}/bin/python
EXP=${BIMC_ROOT}/experiments
SRC=${EXP}/tiebreak_campaign_upgrade_source_20260815
FULL=failure2_base_guard_semantic_soft
STAMP=20260815
LOG=${EXP}/last_three_upgrade.log

say() { echo "[$(date --iso-8601=seconds)] $*" | tee -a "${LOG}"; }
say "=== last three sources ==="

prepare() {                      # origin, queue, code_dir_name
  local origin="$1" queue="$2" codename="$3"
  OLD=${EXP}/${origin}
  NEW=${EXP}/${origin}_upgrade_${STAMP}
  rm -rf "${NEW}"; mkdir -p "${NEW}/${codename}"
  for item in "${OLD}"/*; do
    base=$(basename "${item}")
    case "${base}" in derived|results|analysis|logs|code_v*|*.log|COMPLETE|STARTED|*SHA256SUMS|*COMPLETE|*.lock|*.pid) continue;; esac
    cp -a -- "${item}" "${NEW}/${base}" 2>/dev/null || true
  done
  local code_src=""
  for candidate in $(ls -d "${OLD}"/code_v* 2>/dev/null | sort -rV); do
    [[ -f "${candidate}/${queue}" ]] && code_src="${candidate}" && break
  done
  [[ -z "${code_src}" ]] && { say "FAIL ${origin}: no queue"; return 1; }
  cp -a -- "${code_src}/." "${NEW}/${codename}/"
  cp -a -- "${SRC}/." "${NEW}/${codename}/"
  rm -rf "${NEW}/${codename}/__pycache__"
  QUEUE_SRC="${code_src}/${queue}"
  return 0
}

run_one() {                      # origin, envvar, queue, codename
  local origin="$1" envvar="$2" queue="$3" codename="$4"
  NEW=${EXP}/${origin}_upgrade_${STAMP}
  say "--- ${origin}: running"
  ( cd "${NEW}/${codename}" && env "${envvar}=${NEW}" TIEBREAK_VARIANT="${FULL}" \
      BIMC_ROOT="${BIMC_ROOT}" bash "${queue}" ) >"${EXP}/${origin}_last.log" 2>&1
  if [[ $? -eq 0 ]]; then date --iso-8601=seconds >"${NEW}/COMPLETE"; say "OK   ${origin}"
  else say "FAIL ${origin} -- see ${EXP}/${origin}_last.log"; fi
}

# --- bounding multishot: add the deployed rule beside canonical/pooled_raw ---
o=tiebreak_bounding_multishot_20260813
if prepare "$o" run_bounding_multishot_queue.sh code_v1; then
  sed -e "s/for variant in canonical pooled_raw; do/for variant in canonical pooled_raw ${FULL}; do/" \
      -e "s/--variants canonical,pooled_raw/--variants canonical,pooled_raw,${FULL}/" \
      "${QUEUE_SRC}" > "${EXP}/${o}_upgrade_${STAMP}/code_v1/run_bounding_multishot_queue.sh"
  run_one "$o" TIEBREAK_BOUNDING_MULTISHOT_DIR run_bounding_multishot_queue.sh code_v1
fi

# --- bounding one-shot (Table 4) ---
o=tiebreak_bounding_oneshot_20260813
if prepare "$o" run_table4_oneshot_queue.sh code_v1; then
  sed -e "s/--variants canonical,cosine,heteroscedastic_raw,heteroscedastic/--variants canonical,cosine,heteroscedastic_raw,heteroscedastic,${FULL}/" \
      -e "s/^\\(\\s*\\)variants=(\\(.*\\))/\\1variants=(\\2 ${FULL})/" \
      "${QUEUE_SRC}" > "${EXP}/${o}_upgrade_${STAMP}/code_v1/run_table4_oneshot_queue.sh"
  run_one "$o" TIEBREAK_TABLE4_ONESHOT_DIR run_table4_oneshot_queue.sh code_v1
fi

# --- HyCal multishot: standard --variant patching applies ---
o=tiebreak_hycal_multishot_20260812
if prepare "$o" run_hycal_multishot_table1_queue.sh code_v1; then
  if "${PY}" "${SRC}/patch_queue_variant.py" "${QUEUE_SRC}" \
      --rewrite "tiebreak_multishot_20260811=tiebreak_multishot_upgrade_${STAMP}" \
      --rewrite "${WORK_ROOT}/newVolume=${WORK_ROOT}/data" \
      --rewrite "${CONDA_ROOT}=${CONDA_ROOT}" \
      --out "${EXP}/${o}_upgrade_${STAMP}/code_v1/run_hycal_multishot_table1_queue.sh" \
      >>"${LOG}" 2>&1; then
    run_one "$o" VENUE_HYCAL_MULTISHOT_DIR run_hycal_multishot_table1_queue.sh code_v1
  else
    say "FAIL ${o}: patch"
  fi
fi

say "=== last three finished ==="
date --iso-8601=seconds >"${EXP}/LAST_THREE_DONE_${STAMP}"
