#!/usr/bin/env bash
N=${WORK_ROOT}/tiebreak-provider-transfer-20261121
bash ${N}/code/v5/regress_v5.sh workerb > ${N}/v5/logs/regress_workerb.log 2>&1 || { echo REGRESSION_FAILED > ${N}/v5/FAILED_workerb; exit 1; }
exec bash ${N}/code/v5/run_v5_jobs.sh workerb shots:1 shots:3 shots:10 shots:15 shots:20 orders corruption \
  ablation:final_comparative_only ablation:class_name_only ablation:final_mismatched_comparative
