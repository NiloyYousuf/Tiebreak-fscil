#!/usr/bin/env bash
set -Eeuo pipefail

EXP=${BIMC_ROOT}/experiments
PID_FILE=${EXP}/tiebreak_final_guardfree_workerb_master_20260816.pid
LOG=${EXP}/tiebreak_final_guardfree_workerb_gpu_guard_20260816.log
DATATHON_ROOT='${WORK_ROOT}/USA Datathon_OG'
DATATHON_ENTRIES=(
  'analysis/a1_reasoning_score.py'
  'analysis/b6_ability_score.py'
)
DATATHON_WAITERS=(
  'analysis/logs/a1_autowait.sh'
  'analysis/logs/b6_autowait.sh'
)

test "$(hostname)" = WORKERB-M-Lab
test -f "${PID_FILE}"
master=$(tr -d '\n' <"${PID_FILE}")
[[ "${master}" =~ ^[0-9]+$ ]]

say() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" >>"${LOG}"; }
say "guard start for FSCIL master ${master}"

while kill -0 "${master}" 2>/dev/null; do
  # Detect the launcher process before it allocates VRAM.  Waiting for it to
  # appear in nvidia-smi leaves a short interval in which vLLM can exhaust the
  # card and kill the protected FSCIL worker.
  mapfile -t candidate_pids < <(
    for entry in "${DATATHON_ENTRIES[@]}"; do
      pgrep -f -- "${entry}" || true
    done | sort -nu
  )
  for pid in "${candidate_pids[@]}"; do
    test -d "/proc/${pid}" || continue
    cwd=$(readlink -f "/proc/${pid}/cwd" 2>/dev/null || true)
    args=$(ps -o args= -p "${pid}" 2>/dev/null || true)
    entry_match=0
    for entry in "${DATATHON_ENTRIES[@]}"; do
      [[ "${args}" == *"${entry}"* ]] && entry_match=1
    done
    if [[ "${cwd}" != "${DATATHON_ROOT}" || "${entry_match}" -ne 1 ]]; then
      continue
    fi

    pgid=$(ps -o pgid= -p "${pid}" | tr -d ' ')
    [[ "${pgid}" =~ ^[0-9]+$ ]]
    mapfile -t members < <(
      ps -eo pid=,pgid=,user=,args= |
        awk -v group="${pgid}" '$2 == group {print $1}'
    )
    test "${#members[@]}" -ge 1
    safe=1
    for member in "${members[@]}"; do
      test "$(ps -o user= -p "${member}" | tr -d ' ')" = workerb || safe=0
      test "$(readlink -f "/proc/${member}/cwd" 2>/dev/null || true)" = \
        "${DATATHON_ROOT}" || safe=0
      member_args=$(ps -o args= -p "${member}" 2>/dev/null || true)
      member_match=0
      for marker in "${DATATHON_ENTRIES[@]}" "${DATATHON_WAITERS[@]}"; do
        [[ "${member_args}" == *"${marker}"* ]] && member_match=1
      done
      [[ "${member_match}" -eq 1 ]] || safe=0
    done
    if test "${safe}" -ne 1; then
      say "refused unsafe process-group match pgid=${pgid}"
      continue
    fi
    say "terminating unrelated Datathon launcher group pgid=${pgid} members=${members[*]}"
    kill -TERM -- "-${pgid:?}"
  done
  sleep 0.25
done

say "guard stop; FSCIL master ${master} exited"
