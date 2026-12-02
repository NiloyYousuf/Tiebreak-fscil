#!/usr/bin/env bash
# workerb lane for the provider-transfer campaign: an isolated vLLM 0.11.0 venv and the Qwen3-8B snapshot used on WORKERA.
set -euo pipefail
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
mkdir -p $N/{code,banks/qwen3-8b,canonical_banks,logs,tmp,hf}
export TMPDIR=$N/tmp PIP_CACHE_DIR=$N/tmp/pip HF_HOME=$N/hf
python3 -m venv $N/venv
$N/venv/bin/pip install -q --upgrade pip
$N/venv/bin/pip install -q vllm==0.11.0 transformers==4.57.1
$N/venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
print("snapshot", p)
PY
$N/venv/bin/pip freeze > $N/logs/venv_freeze.txt
echo SETUP_DONE
