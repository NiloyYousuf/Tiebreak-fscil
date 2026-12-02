#!/usr/bin/env bash
# workerb: download the two larger generators (4-bit, revision-pinned) onto the NLP volume, which has the most free
# space on workerb (newVolume is 86% full). Weights and caches only; no generation here.
set -euo pipefail
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121      # venv, code, markers, small banks
L=${WORK_ROOT}/tiebreak-provider-transfer-20261121            # model weights and large-model banks
mkdir -p $L/{hf,tmp,logs}
export HF_HOME=$L/hf TMPDIR=$L/tmp HF_HUB_ENABLE_HF_TRANSFER=0
df -h $L | tail -1
$N/venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for rid, rev in [("Qwen/Qwen3-30B-A3B-GPTQ-Int4", "9b534e4318b7ebc3c961a839f13eb18b1833f441"),
                 ("RedHatAI/Mistral-Small-24B-Instruct-2501-quantized.w4a16", "6d2bf2e817f585f0022f618357101e76e0708613")]:
    p = snapshot_download(rid, revision=rev,
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"])
    print("snapshot", rid, p, flush=True)
PY
df -h $L | tail -1
echo DOWNLOAD_DONE
