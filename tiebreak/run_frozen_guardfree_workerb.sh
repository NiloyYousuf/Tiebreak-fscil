#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
BASE_SOURCE=${EXP}/tiebreak_campaign_upgrade_source_20260815
export BIMC_ROOT=${ROOT_DIR}
export TIEBREAK_PYTHON=${PYTHON_BIN}

test "$(hostname)" = WORKERB-M-Lab
test -x "${PYTHON_BIN}"
test -d "${SOURCE}"
test -f "${BASE_SOURCE}/arms.py"
test -f "${BASE_SOURCE}/derive.py"
test -f "${BASE_SOURCE}/core.py"
if test -f "${EXP}/TIEBREAK_FINAL_GUARDFREE_WORKERB_COMPLETE_20260816"; then exit 0; fi
if test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')"; then
  printf 'GPU is not idle; refusing to compete with another job\n' >&2
  exit 75
fi

prepare_exact_run() {
  local name=$1
  local run=${EXP}/${name}
  if test -f "${run}/COMPLETE"; then return 0; fi
  if test -e "${run}"; then
    # Resume only an exact snapshot created by this campaign.  Every queue is
    # itself artifact-aware and revalidates completed files before skipping
    # them, so an interruption never requires deleting valid work.
    test -d "${run}/code_v1"
    test "$(tr -d '\n' <"${run}/BASE_SOURCE")" = "${BASE_SOURCE}"
    cmp -s "${run}/code_v1/submitted_tiebreak.py" "${SOURCE}/submitted_tiebreak.py"
    cmp -s "${run}/code_v1/design_tiebreak.py" "${SOURCE}/design_tiebreak.py"
    cmp -s "${run}/code_v1/FINAL_TIEBREAK_FREEZE_20260816.json" \
      "${SOURCE}/FINAL_TIEBREAK_FREEZE_20260816.json"
    if test -f "${run}/FROZEN_VARIANT"; then
      test "$(tr -d '\n' <"${run}/FROZEN_VARIANT")" = failure2_semantic_soft
    fi
    printf 'resuming validated exact run: %s\n' "${run}"
    return 0
  fi
  mkdir -p "${run}/code_v1"
  # The exact-suite overlay intentionally contains only TIEBREAK-owned files.
  # Seed each immutable run snapshot with the already-audited shared BiMC
  # modules, then overlay the frozen TIEBREAK source.  This keeps imports local to
  # the hashed run snapshot instead of relying on a mutable PYTHONPATH.
  cp -a -- "${BASE_SOURCE}/." "${run}/code_v1/"
  cp -a -- "${SOURCE}/." "${run}/code_v1/"
  printf '%s\n' "${BASE_SOURCE}" >"${run}/BASE_SOURCE"
}

prepare_exact_run tiebreak_final_guardfree_multishot_20260816
bash "${SOURCE}/run_frozen_guardfree_multishot_queue.sh"

prepare_exact_run tiebreak_final_guardfree_components_20260816
bash "${SOURCE}/run_frozen_guardfree_component_queue.sh"

prepare_exact_run tiebreak_final_guardfree_bounding_20260816
bash "${SOURCE}/run_frozen_guardfree_bounding_queue.sh"

bash "${SOURCE}/run_frozen_guardfree_study_group.sh" workerb
date --iso-8601=seconds >"${EXP}/TIEBREAK_FINAL_GUARDFREE_WORKERB_COMPLETE_20260816"
