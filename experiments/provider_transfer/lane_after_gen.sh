#!/usr/bin/env bash
# lane_after_gen.sh <arm>: start run_arm.sh <arm> once no vLLM generation holds the WORKERA GPU
# (derivation and evaluation need a few GB of GPU memory that vLLM's 80% reservation leaves too tight).
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
while pgrep -f "${R}/code/generate_bank.py" >/dev/null; do sleep 60; done
exec bash "${R}/code/run_arm.sh" "$1"
