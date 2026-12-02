#!/bin/bash
# Wait for the multishot regeneration to finish, then run every dependent study.
#
# Seven of the remaining studies read their operating points from multishot, so
# they cannot start until it lands.  Waiting here rather than by hand keeps the
# GPU busy across the handover instead of idling until someone notices.
set -u

EXP=${BIMC_ROOT}/experiments
SRC=${EXP}/tiebreak_campaign_upgrade_source_20260815
M=${EXP}/tiebreak_multishot_upgrade_20260815
LOG=${EXP}/chain_after_multishot.log

say() { echo "[$(date --iso-8601=seconds)] $*" | tee -a "${LOG}"; }

say "waiting for multishot completion"
while true; do
  derived=$(find "${M}/derived" -name '*.json' 2>/dev/null | wc -l)
  results=$(find "${M}/results" -name '*.json' 2>/dev/null | wc -l)
  if [[ "${derived}" -eq 108 && "${results}" -eq 36 ]]; then
    say "multishot complete: derived=${derived} results=${results}"
    break
  fi
  # If nothing is running and it is not finished, stop rather than spin forever.
  if ! pgrep -f 'run_multishot_multiscore_queue|derive_multiscore_compact|run_exact_multiscore' >/dev/null; then
    say "multishot stopped early (derived=${derived} results=${results}); not chaining"
    exit 1
  fi
  sleep 120
done

say "starting remaining components"
cd "${SRC}" || exit 1
bash run_all_remaining_upgrade.sh >>"${LOG}" 2>&1
say "remaining components finished"
