#!/bin/bash
# Regenerate the sources that sit outside the campaign layout.
#
# HyCal and FDR are scorer rows inside Table 1, so leaving them on the old rule
# would make the main table mix two methods.  The bounding studies back the
# supplement's bounded-vs-unbounded evidence.
set -u

export BIMC_ROOT=${BIMC_ROOT}
PY=${CONDA_ENV}/bin/python
EXP=${BIMC_ROOT}/experiments
SRC=${EXP}/tiebreak_campaign_upgrade_source_20260815
VARIANT=failure2_base_guard_semantic_soft
STAMP=20260815
LOG=${EXP}/final_sources_upgrade.log

COMPONENTS=(
  "run_hycal_queue.sh|VENUE_HYCAL_DIR|tiebreak_hycal_20260811"
  "run_fdr_matched_queue.sh|VENUE_FDR_RUN_DIR|tiebreak_fdr_20260812"
  "run_bounding_multishot_queue.sh|TIEBREAK_BOUNDING_MULTISHOT_DIR|tiebreak_bounding_multishot_20260813"
  "run_table4_oneshot_queue.sh|TIEBREAK_TABLE4_ONESHOT_DIR|tiebreak_bounding_oneshot_20260813"
  "run_hycal_multishot_table1_queue.sh|VENUE_HYCAL_MULTISHOT_DIR|tiebreak_hycal_multishot_20260812"
)

say() { echo "[$(date --iso-8601=seconds)] $*" | tee -a "${LOG}"; }
say "=== final sources, variant=${VARIANT} ==="

for entry in "${COMPONENTS[@]}"; do
  queue="${entry%%|*}"; rest="${entry#*|}"
  envvar="${rest%%|*}"; origin="${rest##*|}"
  OLD=${EXP}/${origin}
  NEW=${EXP}/${origin}_upgrade_${STAMP}
  [[ -f "${NEW}/COMPLETE" ]] && { say "SKIP ${origin}"; continue; }

  code_src=""
  for candidate in $(ls -d "${OLD}"/code_v* 2>/dev/null | sort -rV); do
    [[ -f "${candidate}/${queue}" ]] && code_src="${candidate}" && break
  done
  [[ -z "${code_src}" ]] && for candidate in "${EXP}"/tiebreak_fdr_20260812/code_v1; do
    [[ -f "${candidate}/${queue}" ]] && code_src="${candidate}" && break
  done
  [[ -z "${code_src}" ]] && { say "FAIL ${origin}: queue ${queue} not found"; continue; }

  say "--- ${origin}: preparing from ${code_src}"
  rm -rf "${NEW}"; mkdir -p "${NEW}/code_v1"
  for item in "${OLD}"/*; do
    base=$(basename "${item}")
    case "${base}" in derived|results|analysis|logs|code_v*|*.log|COMPLETE|STARTED|*SHA256SUMS|*COMPLETE) continue;; esac
    cp -a -- "${item}" "${NEW}/${base}" 2>/dev/null || true
  done
  cp -a -- "${code_src}/." "${NEW}/code_v1/"
  cp -a -- "${SRC}/." "${NEW}/code_v1/"
  rm -rf "${NEW}/code_v1/__pycache__"

  # HyCal and FDR were authored on the second host, so their queues assert its
  # mount and interpreter.  Rewrite them here to keep every Table 1 row on one
  # machine rather than splitting the main table across two.
  "${PY}" "${SRC}/patch_queue_variant.py" "${code_src}/${queue}" \
    --rewrite "tiebreak_multishot_20260811=tiebreak_multishot_upgrade_${STAMP}" \
    --rewrite "${WORK_ROOT}/newVolume=${WORK_ROOT}/data" \
    --rewrite "${CONDA_ROOT}=${CONDA_ROOT}" \
    --out "${NEW}/code_v1/${queue}" >>"${LOG}" 2>&1 \
    || { say "FAIL ${origin}: patch"; continue; }

  say "--- ${origin}: running"
  ( cd "${NEW}/code_v1" && env "${envvar}=${NEW}" TIEBREAK_VARIANT="${VARIANT}" \
      BIMC_ROOT="${BIMC_ROOT}" bash "${queue}" ) >"${EXP}/${origin}_final.log" 2>&1
  if [[ $? -eq 0 ]]; then
    date --iso-8601=seconds >"${NEW}/COMPLETE"; say "OK   ${origin}"
  else
    say "FAIL ${origin} -- see ${EXP}/${origin}_final.log"
  fi
done

say "=== final sources finished ==="
date --iso-8601=seconds >"${EXP}/FINAL_SOURCES_DONE_${STAMP}"
