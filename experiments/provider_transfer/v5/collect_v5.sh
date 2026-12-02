#!/usr/bin/env bash
# Collect the code_v5 eight-scorer studies: reduce every result file on each worker (reduce_v5.py) and copy the
# small summaries into collected/v5/, the probes into paper/data/probe/, and the logs of failures/restarts.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)               # experiments/provider-transfer-20261121
PAPER=$(cd "${HERE}/../../paper" && pwd)
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
GLOBS="'v5/providers/*/results/*.json' 'v5/shots/*/results/*.json' 'v5/backbones/*/results/*.json' 'v5/orders/results/*.json' \
'v5/corruption/*/*.json' 'v5/sensitivity/results/*/*.json' 'v5/ablations/*/results/*.json' 'v5/bias/results/*.json'"
mkdir -p "${HERE}/collected/v5"
ssh -o BatchMode=yes workera "cd ${R} && python3 code/v5/reduce_v5.py ${R} ${R}/v5/summary_workera.json ${GLOBS}"
ssh -o BatchMode=yes ${WORKER_HOST} "cd ${N} && python3 code/v5/reduce_v5.py ${N} ${N}/v5/summary_workerb.json ${GLOBS}"
scp -q "workera:${R}/v5/summary_workera.json" "${HERE}/collected/v5/"
scp -q "${WORKER_HOST}:${N}/v5/summary_workerb.json" "${HERE}/collected/v5/"
scp -q "workera:${R}/code_v5/CODE_V5_PROVENANCE.json" "${HERE}/collected/v5/"
scp -q "workera:${R}/RESTARTS.txt" "${HERE}/collected/"
mkdir -p "${PAPER}/data/probe"
for f in geometry_cifar100.json geometry_cub200.json geometry_miniimagenet.json case_cub200.json; do
  ssh -o BatchMode=yes workera "test -f ${R}/v5/probe/${f}" && scp -q "workera:${R}/v5/probe/${f}" "${PAPER}/data/probe/${f}"
done
rm -f "${PAPER}/data/probe/case2_cub200.json" "${PAPER}/data/probe/case2_cifar100.json"
echo "collected v5 summaries and probes"
