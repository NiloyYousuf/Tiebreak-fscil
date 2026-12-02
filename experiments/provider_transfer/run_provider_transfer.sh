#!/usr/bin/env bash
# Whole provider-transfer campaign on WORKERA, sequentially: the arms, then the audit and hashes. The banks of the
# 4-bit qwen3-30b-a3b and mistral-small-24b arms are generated on workerb and copied into banks/<arm>/ first.
# The arms are independent and can also run as parallel lanes (see README: since 21 November 2026
# gemini-reencode and ministral-8b run in parallel on WORKERA and Qwen3-8B CUB-200 generation on workerb).
set -Eeuo pipefail
C=${WORK_ROOT}/tiebreak-provider-transfer-20261121/code
for arm in gemini-reencode qwen3-8b ministral-8b qwen3-30b-a3b mistral-small-24b; do bash "${C}/run_arm.sh" "${arm}" "${SEQS:-256}"; done
bash "${C}/finalize.sh"
