#!/usr/bin/env bash
# Waits for the last arm, then runs the scorer diagnostics and the campaign finalization (audit, hashes, COMPLETE).
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
until [[ -f ${R}/ARM_mistral-small-24b.COMPLETE ]]; do
  [[ -f ${R}/ARM_mistral-small-24b.FAILED ]] && { echo "mistral-small-24b failed"; exit 1; }
  sleep 30
done
bash "${R}/code/extra_scorers/run_diagnostics.sh" && bash "${R}/code/finalize.sh" && echo FINISHED
