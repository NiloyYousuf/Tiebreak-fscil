#!/usr/bin/env bash
# Local watcher for the provider-transfer lanes on WORKERA and workerb. It prints one EVENT line and exits when
# something needs attention: a WORKERA reboot, an arm finishing or failing, a lane dying without a marker, or the
# workerb Qwen3-8B CUB-200 lane finishing, failing or dying. Run it again after handling the event.
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
WORKERB=${WORKER_HOST}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
WORKERA_Q="uptime -s; cd $R; ls ARM_*.COMPLETE COMPLETE SCORERS.COMPLETE 2>/dev/null | tr '\n' ' '; echo; ls ARM_*.FAILED FAILED SCORERS.FAILED 2>/dev/null | tr '\n' ' '; echo; \
for a in \$(ls ARM_*.STARTED 2>/dev/null | sed 's/ARM_//; s/.STARTED//'); do \
[ -f ARM_\$a.COMPLETE ] || [ -f ARM_\$a.FAILED ] || pgrep -f \"(run_arm|lane_after_gen|gpu_queue).sh.* \$a\" >/dev/null || echo -n \"DEAD:\$a \"; done; \
[ -f SCORERS.STARTED ] && ! [ -f SCORERS.COMPLETE ] && ! [ -f SCORERS.FAILED ] && ! pgrep -f run_scorers.sh >/dev/null && echo -n \"DEAD:scorers \""
WORKERB_Q="cd $N; ls WORKERB_*.COMPLETE WORKERB_*.FAILED 2>/dev/null | tr '\n' ' '; echo; \
[ -f WORKERB_qwen3-8b_cub200.STARTED ] && ! [ -f WORKERB_qwen3-8b_cub200.COMPLETE ] && ! [ -f WORKERB_qwen3-8b_cub200.FAILED ] && \
! pgrep -f run_workerb_qwen_cub.sh >/dev/null && echo DEAD; \
for a in qwen3-30b-a3b mistral-small-24b; do [ -f WORKERB_\$a.STARTED ] && ! [ -f WORKERB_\$a.COMPLETE ] && ! [ -f WORKERB_\$a.FAILED ] && \
! pgrep -f run_workerb_large.sh >/dev/null && echo DEAD; done; pgrep -f run_workerb_large.sh >/dev/null || ls WORKERB_mistral-small-24b.COMPLETE >/dev/null 2>&1 || echo LARGE_LANE_GONE"

b0=$(timeout 60 $SSH workera "$WORKERA_Q" 2>/dev/null); n0=$(timeout 60 $SSH $WORKERB "$WORKERB_Q" 2>/dev/null)
boot0=$(sed -n 1p <<<"$b0"); comp0=$(sed -n 2p <<<"$b0"); ndone0=$(sed -n 1p <<<"$n0")
echo "watching from boot=$boot0 complete=[$comp0] workerb=[$ndone0]"
while true; do
  sleep 120
  b=$(timeout 60 $SSH workera "$WORKERA_Q" 2>/dev/null)
  if [[ -n $b ]]; then
    [[ $(sed -n 1p <<<"$b") != "$boot0" ]] && { echo "EVENT workera rebooted ($(sed -n 1p <<<"$b"))"; exit 0; }
    [[ $(sed -n 2p <<<"$b") != "$comp0" ]] && { echo "EVENT workera complete: $(sed -n 2p <<<"$b")"; exit 0; }
    [[ -n $(sed -n 3p <<<"$b") ]] && { echo "EVENT workera failed: $(sed -n 3p <<<"$b")"; exit 0; }
    [[ -n $(sed -n 4p <<<"$b") ]] && { echo "EVENT workera lane dead: $(sed -n 4p <<<"$b")"; exit 0; }
  fi
  n=$(timeout 60 $SSH $WORKERB "$WORKERB_Q" 2>/dev/null)
  if [[ -n $n ]]; then
    [[ $(sed -n 1p <<<"$n") != "$ndone0" ]] && { echo "EVENT workerb: $(sed -n 1p <<<"$n")"; exit 0; }
    grep -q DEAD <<<"$n" && { echo "EVENT workerb lane dead"; exit 0; }
    grep -q LARGE_LANE_GONE <<<"$n" && { echo "EVENT workerb large-model lane exited"; exit 0; }
  fi
done
