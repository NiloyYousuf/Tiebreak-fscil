#!/usr/bin/env bash
# workerb lane (regression already passed: v5/regression/PASS); completed jobs are skipped by their outputs.
# The three axis-control ablations moved to WORKERA on 23 November 2026 to balance the two GPUs.
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
test -f ${N}/v5/regression/PASS
exec bash ${N}/code/v5/run_v5_jobs.sh workerb shots:15 shots:20 orders corruption
