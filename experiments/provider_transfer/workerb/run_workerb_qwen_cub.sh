#!/usr/bin/env bash
# workerb lane: Qwen3-8B CUB-200 generation, resumed from the WORKERA checkpoint (22,000 of 39,800 directions).
# Waits for setup.sh; same generator, decoding and model revision as on WORKERA. Markers: WORKERB_qwen3-8b_cub200.*
set -Eeuo pipefail
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
trap 'printf "exit=%d time=%s\n" "$?" "$(date --iso-8601=seconds)" > "${N}/WORKERB_qwen3-8b_cub200.FAILED"' ERR
while ! grep -q SETUP_DONE "${N}/logs/setup.log" 2>/dev/null; do
  pgrep -f "${N}/setup.sh" >/dev/null || pgrep -f "bash setup.sh" >/dev/null || { echo "setup ended without SETUP_DONE"; false; }
  sleep 30
done
export TMPDIR=${N}/tmp HF_HOME=${N}/hf HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
SNAP=$(ls -d ${N}/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218)
date --iso-8601=seconds > "${N}/WORKERB_qwen3-8b_cub200.STARTED"
"${N}/venv/bin/python" "${N}/code/generate_bank.py" \
  --canonical-bank "${N}/canonical_banks/cub200_prompt_tensor_legacy.json" \
  --model "${SNAP}" --model-id Qwen/Qwen3-8B --provider qwen3-8b \
  --out "${N}/banks/qwen3-8b/cub200.json" --checkpoint "${N}/banks/qwen3-8b/cub200.checkpoint.jsonl" \
  --gpu-mem 0.80 >> "${N}/logs/generate_qwen3-8b_cub200.log" 2>&1
trap - ERR
date --iso-8601=seconds > "${N}/WORKERB_qwen3-8b_cub200.COMPLETE"
