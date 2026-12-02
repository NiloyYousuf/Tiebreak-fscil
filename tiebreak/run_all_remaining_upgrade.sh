#!/bin/bash
# Regenerate every remaining paper component under the promoted rule.
#
# For each study: build a run directory that keeps the study's frozen INPUTS
# (backbone bundles, prompt subsets, corruption and order manifests, derived
# temperatures) and drops its method-dependent OUTPUTS, so nothing stale is
# reused and nothing expensive is rebuilt.  The study's own queue is reused
# verbatim apart from the injected --variant switch.
set -u

export BIMC_ROOT=${BIMC_ROOT}
PY=${CONDA_ENV}/bin/python
EXP=${BIMC_ROOT}/experiments
SRC=${EXP}/tiebreak_campaign_upgrade_source_20260815
VARIANT=failure2_base_guard_semantic_soft
STAMP=20260815
MASTER_LOG=${EXP}/all_remaining_upgrade.log

# queue script | env var | original run dir
COMPONENTS=(
  "run_support_corruption_queue.sh|TIEBREAK_CORRUPTION_DIR|tiebreak_support_corruption_20260811"
  "run_novel_order_queue.sh|TIEBREAK_ORDER_DIR|tiebreak_novel_orders_20260811"
  "run_selector_stability_queue.sh|TIEBREAK_SELECTOR_DIR|tiebreak_selector_stability_20260811"
  "run_operating_sensitivity_queue.sh|TIEBREAK_SENSITIVITY_DIR|tiebreak_operating_sensitivity_20260811"
  "run_calibration_multiscore_queue.sh|TIEBREAK_CALIBRATION_DIR|tiebreak_calibration_20260811"
  "run_rich_failure_queue.sh|TIEBREAK_FAILURE_DIR|tiebreak_rich_failures_20260811"
  "run_runtime_invariance_queue.sh|TIEBREAK_RUNTIME_DIR|tiebreak_runtime_invariance_20260811"
  "run_pair_member_multiscore_queue.sh|TIEBREAK_MEMBER_DIR|tiebreak_prompt_members_20260811"
  "run_pair_member_bimc_ens_all_datasets_queue.sh|TIEBREAK_MEMBER_ALL_DIR|tiebreak_prompt_members_all_datasets_20260812"
  "run_backbone_multiscore_queue.sh|TIEBREAK_BACKBONE_DIR|tiebreak_backbones_all_datasets_20260812"
)

say() { echo "[$(date --iso-8601=seconds)] $*" | tee -a "${MASTER_LOG}"; }

say "=== remaining-component regeneration started, variant=${VARIANT} ==="

for entry in "${COMPONENTS[@]}"; do
  queue="${entry%%|*}"
  rest="${entry#*|}"
  envvar="${rest%%|*}"
  origin="${rest##*|}"

  OLD=${EXP}/${origin}
  NEW=${EXP}/${origin}_upgrade_${STAMP}

  if [[ -f "${NEW}/COMPLETE" ]]; then
    say "SKIP ${origin} (already complete)"
    continue
  fi

  # Locate the queue inside whichever code_v* the study shipped.
  code_src=""
  for candidate in $(ls -d "${OLD}"/code_v* 2>/dev/null | sort -rV); do
    [[ -f "${candidate}/${queue}" ]] && code_src="${candidate}" && break
  done
  if [[ -z "${code_src}" ]]; then
    for candidate in "${EXP}"/tiebreak_fdr_20260812/code_v1; do
      [[ -f "${candidate}/${queue}" ]] && code_src="${candidate}" && break
    done
  fi
  if [[ -z "${code_src}" ]]; then
    say "FAIL ${origin}: queue ${queue} not found"
    continue
  fi

  say "--- ${origin}: preparing from ${code_src}"
  rm -rf "${NEW}"
  mkdir -p "${NEW}"

  # Keep frozen inputs; drop method-dependent outputs.
  if [[ -d "${OLD}" ]]; then
    for item in "${OLD}"/*; do
      base=$(basename "${item}")
      case "${base}" in
        derived|results|analysis|logs|code_v*|*.log|COMPLETE|STARTED|*SHA256SUMS|*COMPLETE) continue;;
      esac
      cp -a -- "${item}" "${NEW}/${base}" 2>/dev/null || true
    done
  fi

  mkdir -p "${NEW}/code_v1"
  cp -a -- "${code_src}/." "${NEW}/code_v1/"     # study deps and analyzers
  cp -a -- "${SRC}/." "${NEW}/code_v1/"          # upgraded chain wins
  rm -rf "${NEW}/code_v1/__pycache__"

  if ! "${PY}" "${SRC}/patch_queue_variant.py" "${code_src}/${queue}" \
      --rewrite "tiebreak_multishot_20260811=tiebreak_multishot_upgrade_${STAMP}" \
      --out "${NEW}/code_v1/${queue}" >>"${MASTER_LOG}" 2>&1; then
    say "FAIL ${origin}: queue patch produced no known invocation"
    continue
  fi

  say "--- ${origin}: running"
  (
    cd "${NEW}/code_v1" || exit 1
    env "${envvar}=${NEW}" TIEBREAK_VARIANT="${VARIANT}" BIMC_ROOT=${BIMC_ROOT} \
      bash "${queue}"
  ) >"${EXP}/${origin}_upgrade.log" 2>&1

  status=$?
  if [[ ${status} -eq 0 ]]; then
    date --iso-8601=seconds >"${NEW}/COMPLETE"
    say "OK   ${origin}"
  else
    say "FAIL ${origin} (exit ${status}) -- see ${EXP}/${origin}_upgrade.log"
  fi
done

say "=== remaining-component regeneration finished ==="
date --iso-8601=seconds >"${EXP}/ALL_REMAINING_UPGRADE_DONE_${STAMP}"
