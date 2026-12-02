#!/usr/bin/env bash
# After all five arms are complete: text audit of every bank, hashes, and the campaign COMPLETE marker.
set -Eeuo pipefail
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
for arm in gemini-reencode qwen3-8b ministral-8b qwen3-30b-a3b mistral-small-24b; do
  [[ -f ${R}/ARM_${arm}.COMPLETE ]] || { echo "arm ${arm} not complete"; exit 1; }
done
trap 'printf "exit=%d time=%s\n" "$?" "$(date --iso-8601=seconds)" > "${R}/FAILED"' ERR
python3 "${R}/code/audit_banks.py" --run-dir "${R}" --out "${R}/analysis/prompt_audit.json" > "${R}/logs/audit.log" 2>&1
(cd "${R}" && sha256sum banks/*/*.json caches/*/*.pt derived/*/k5/*.json results/*/k5/*.json \
   analysis/*.json analysis/*/* code/*.py code/*.sh code/extra_scorers/* code_v3/CODE_V3_PROVENANCE.json \
   scorers/derived/*.json scorers/results/*.json scorers/analysis/* scorers/diagnostics/*.json > RUN_SHA256SUMS)
trap - ERR
date --iso-8601=seconds > "${R}/COMPLETE"
