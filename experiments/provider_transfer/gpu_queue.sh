#!/usr/bin/env bash
# gpu_queue.sh <arm>...: run the given arms one at a time on WORKERA's single GPU. An exact evaluation
# (run_exact_multiscore.py) uses nearly all of the 24 GB card, so arms cannot share it. Every arm holds
# ${R}/gpu.lock while it runs; arms queued by another gpu_queue.sh call wait for the lock.
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
# An arm started before this queue existed (run_arm.sh without the lock) is waited for first.
while pgrep -f "code/run_arm.sh" >/dev/null && ! pgrep -f "flock .*gpu.lock" >/dev/null; do sleep 30; done
for arm in "$@"; do
  echo "$(date --iso-8601=seconds) queued ${arm}"
  flock "${R}/gpu.lock" bash "${R}/code/run_arm.sh" "${arm}"
  echo "$(date --iso-8601=seconds) ${arm} exit=$?"
done
