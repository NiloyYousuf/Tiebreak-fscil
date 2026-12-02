#!/usr/bin/env bash
# workerb lane for the two larger generators, run one after the other on workerb's GPU once the Qwen3-8B CUB-200 lane
# and the downloads have finished. Same generator, instructions and decoding as the 8B providers; the larger
# models are 4-bit checkpoints, run with at most 64 concurrent sequences (256 does not fit next to their weights
# when vLLM warms up the sampler). Banks go to the NLP volume; markers WORKERB_<arm>.* sit in the newVolume run dir.
set -Eeuo pipefail
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
L=${WORK_ROOT}/tiebreak-provider-transfer-20261121
CUR=none
trap 'printf "exit=%d time=%s\n" "$?" "$(date --iso-8601=seconds)" > "${N}/WORKERB_${CUR}.FAILED"' ERR
until [[ -f ${N}/WORKERB_qwen3-8b_cub200.COMPLETE ]]; do
  [[ -f ${N}/WORKERB_qwen3-8b_cub200.FAILED ]] && { echo "Qwen3-8B lane failed; not starting"; exit 1; }
  sleep 60
done
export TMPDIR=${L}/tmp HF_HOME=${L}/hf HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
declare -A REPO=([qwen3-30b-a3b]=Qwen/Qwen3-30B-A3B-GPTQ-Int4
                 [mistral-small-24b]=RedHatAI/Mistral-Small-24B-Instruct-2501-quantized.w4a16)
declare -A REV=([qwen3-30b-a3b]=9b534e4318b7ebc3c961a839f13eb18b1833f441
                [mistral-small-24b]=6d2bf2e817f585f0022f618357101e76e0708613)
for arm in qwen3-30b-a3b mistral-small-24b; do
  CUR=${arm}
  [[ -f ${N}/WORKERB_${arm}.COMPLETE ]] && continue
  rm -f "${N}/WORKERB_${arm}.FAILED"
  date --iso-8601=seconds > "${N}/WORKERB_${arm}.STARTED"
  repo=${REPO[$arm]}
  # each model starts as soon as its own download has finished (download_large.sh prints "snapshot <repo>")
  until grep -q "snapshot ${repo} " "${L}/logs/download_large.log" 2>/dev/null; do
    pgrep -f download_large.sh >/dev/null || grep -q "snapshot ${repo} " "${L}/logs/download_large.log" || { echo "download of ${repo} ended without a snapshot"; false; }
    sleep 60
  done
  snap=${L}/hf/hub/models--${repo//\//--}/snapshots/${REV[$arm]}
  test -d "${snap}"
  mkdir -p "${L}/banks/${arm}"
  for ds in cifar100 miniimagenet cub200; do
    bank=${L}/banks/${arm}/${ds}.json
    [[ -f ${bank} ]] && continue
    "${N}/venv/bin/python" "${N}/code/generate_bank.py" \
      --canonical-bank "${N}/canonical_banks/${ds}_prompt_tensor_legacy.json" \
      --model "${snap}" --model-id "${repo}" --provider "${arm}" \
      --out "${bank}" --checkpoint "${L}/banks/${arm}/${ds}.checkpoint.jsonl" \
      --gpu-mem 0.88 --max-num-seqs 64 >> "${L}/logs/generate_${arm}_${ds}.log" 2>&1
  done
  date --iso-8601=seconds > "${N}/WORKERB_${arm}.COMPLETE"
done
trap - ERR
