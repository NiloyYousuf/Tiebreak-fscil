#!/usr/bin/env bash
# Local watcher for the code_v5 job lanes on WORKERA and workerb: prints one EVENT line and exits when a lane fails,
# dies without a marker, completes, or WORKERA reboots.
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121; N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
Q='cd $D/v5; ls FAILED_* COMPLETE_* 2>/dev/null | tr "\n" " "; echo; pgrep -f "run_v5_jobs.sh|workerb_v5.sh|regress_v5.sh" >/dev/null && echo ALIVE || echo DEAD'
boot0=$(timeout 60 $SSH workera 'uptime -s')
s0b=$(timeout 60 $SSH workera "D=$R; $Q" | head -1); s0n=$(timeout 60 $SSH ${WORKER_HOST} "D=$N; $Q" | head -1)
echo "watching from boot=$boot0 workera=[$s0b] workerb=[$s0n]"
while true; do
  sleep 120
  boot=$(timeout 60 $SSH workera 'uptime -s' 2>/dev/null)
  [[ -n $boot && $boot != "$boot0" ]] && { echo "EVENT workera rebooted ($boot)"; exit 0; }
  for host in workera workerb; do
    if [[ $host == workera ]]; then out=$(timeout 60 $SSH workera "D=$R; $Q" 2>/dev/null); base=$s0b
    else out=$(timeout 60 $SSH ${WORKER_HOST} "D=$N; $Q" 2>/dev/null); base=$s0n; fi
    [[ -z $out ]] && continue
    markers=$(sed -n 1p <<<"$out"); alive=$(sed -n 2p <<<"$out")
    [[ $markers != "$base" ]] && { echo "EVENT $host: $markers"; exit 0; }
    [[ $alive == DEAD && $markers != *COMPLETE* ]] && { echo "EVENT $host lane dead"; exit 0; }
  done
done
