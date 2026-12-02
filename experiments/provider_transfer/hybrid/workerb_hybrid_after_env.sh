#!/usr/bin/env bash
# workerb: start the hybrid lane for miniImageNet as soon as the isolated fscil-env is built.
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
until grep -q FSCIL_ENV_DONE "${N}/logs/setup_fscil_env.log" 2>/dev/null; do
  pgrep -f setup_fscil_env.sh >/dev/null || { echo "env setup ended without FSCIL_ENV_DONE"; exit 1; }
  sleep 30
done
exec bash "${N}/code/hybrid/run_hybrid.sh" workerb miniimagenet
