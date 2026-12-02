#!/bin/bash
# Second-host share of the remaining studies.
#
# Runs the tail of workera's queue so the two hosts converge from opposite ends and
# never work on the same study.  Host provenance is recorded per study, because
# BiMC-Ens is not bit-identical across the two CUDA drivers (<=3e-3 accuracy
# points, three orders below the smallest effect the paper reports) while every
# other scorer is exact.
set -u

export BIMC_ROOT=${BIMC_ROOT}
PY=${CONDA_ENV}/bin/python
EXP=${BIMC_ROOT}/experiments
SRC=${EXP}/tiebreak_campaign_upgrade_source_20260815
VARIANT=failure2_base_guard_semantic_soft
STAMP=20260815
LOG=${EXP}/workerb_share.log

# Reverse of workera's order: workera starts at corruption, this starts at the far end.
# Second pass: calibration and runtime now that their entry points accept
# --variant.  Both previously failed closed rather than deploying canonical.
COMPONENTS=(
  "run_calibration_multiscore_queue.sh|TIEBREAK_CALIBRATION_DIR|tiebreak_calibration_20260811"
  "run_runtime_invariance_queue.sh|TIEBREAK_RUNTIME_DIR|tiebreak_runtime_invariance_20260811"
)

say() { echo "[$(date --iso-8601=seconds)] $*" | tee -a "${LOG}"; }

say "=== workerb share started, variant=${VARIANT} ==="

for entry in "${COMPONENTS[@]}"; do
  queue="${entry%%|*}"
  rest="${entry#*|}"
  envvar="${rest%%|*}"
  origin="${rest##*|}"

  OLD=${EXP}/${origin}
  NEW=${EXP}/${origin}_upgrade_${STAMP}

  [[ -f "${NEW}/COMPLETE" ]] && { say "SKIP ${origin}"; continue; }

  code_src=""
  for candidate in $(ls -d "${OLD}"/code_v* 2>/dev/null | sort -rV); do
    [[ -f "${candidate}/${queue}" ]] && code_src="${candidate}" && break
  done
  [[ -z "${code_src}" ]] && { say "FAIL ${origin}: queue not found"; continue; }

  say "--- ${origin}: preparing"
  rm -rf "${NEW}"; mkdir -p "${NEW}/code_v1"
  for item in "${OLD}"/*; do
    base=$(basename "${item}")
    case "${base}" in
      derived|results|analysis|logs|code_v*|*.log|COMPLETE|STARTED|*SHA256SUMS|*COMPLETE) continue;;
    esac
    cp -a -- "${item}" "${NEW}/${base}" 2>/dev/null || true
  done
  cp -a -- "${code_src}/." "${NEW}/code_v1/"
  cp -a -- "${SRC}/." "${NEW}/code_v1/"
  rm -rf "${NEW}/code_v1/__pycache__"

  # The queues assert workera's mount point and hardcode workera's interpreter, so a
  # second host needs those rewritten too -- otherwise `set -e` kills them
  # before any output reaches the log.
  "${PY}" "${SRC}/patch_queue_variant.py" "${code_src}/${queue}" \
    --rewrite "tiebreak_multishot_20260811=tiebreak_multishot_upgrade_${STAMP}" \
    --rewrite "${BIMC_ROOT}=${BIMC_ROOT}" \
    --rewrite "${WORK_ROOT}/data=${WORK_ROOT}/newVolume" \
    --rewrite "${CONDA_ROOT}=${CONDA_ROOT}" \
    --rewrite "ext4=fuseblk" \
    --out "${NEW}/code_v1/${queue}" >>"${LOG}" 2>&1 \
    || { say "FAIL ${origin}: patch"; continue; }

  say "--- ${origin}: running"
  ( cd "${NEW}/code_v1" && env "${envvar}=${NEW}" TIEBREAK_VARIANT="${VARIANT}" \
      BIMC_ROOT="${BIMC_ROOT}" bash "${queue}" ) >"${EXP}/${origin}_workerb.log" 2>&1
  if [[ $? -eq 0 ]]; then
    echo "workerb" >"${NEW}/HOST"
    date --iso-8601=seconds >"${NEW}/COMPLETE"
    say "OK   ${origin}"
  else
    say "FAIL ${origin} -- see ${EXP}/${origin}_workerb.log"
  fi
done

say "=== workerb share finished ==="
