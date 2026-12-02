#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
export BIMC_ROOT=${ROOT_DIR}
export TIEBREAK_PYTHON=${PYTHON_BIN}

test "$(hostname)" = cse-System-Product-Name
test -x "${PYTHON_BIN}"
test -d "${SOURCE}"
if test -f "${EXP}/TIEBREAK_FINAL_GUARDFREE_WORKERA_COMPLETE_20260816"; then exit 0; fi

# Existing FSCIL work has priority.  Wait for both active component queues and
# their already-installed watcher, then require an idle GPU.  Do not signal or
# replace any process; checking only VRAM would risk entering the short handoff
# gap between the first component queue and its completeness follow-up.
while pgrep -f '/tiebreak_final_components_20260816/|/tiebreak_final_components_completeness_20260816/|/tiebreak_loo_20260816/' >/dev/null; do
  sleep 20
done
while test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')"; do
  sleep 20
done

bash "${SOURCE}/run_frozen_guardfree_study_group.sh" workera
date --iso-8601=seconds >"${EXP}/TIEBREAK_FINAL_GUARDFREE_WORKERA_COMPLETE_20260816"
