#!/usr/bin/env bash
set -Eeuo pipefail
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
export BIMC_ROOT=${BIMC_ROOT} TMPDIR=$R/tmp PYTHONPYCACHEPREFIX=$R/tmp/pycache
PY=${CONDA_ENV}/bin/python
V2=${WORK_ROOT}/tiebreak-final-proof-v2
for ds in cub200 cifar100 miniimagenet; do
  $PY $R/code/probe_geometry.py $ds --code-dir $V2/code --operating-dir $V2/derived/primary/k5     --support-map-dir $BIMC_ROOT/experiments/ojcs_extensions_20260810/support_maps     --seeds 1-20 --pair-seeds 5 --out $R/probe/geometry_$ds.json > $R/logs/probe_$ds.log 2>&1
done
date --iso-8601=seconds > $R/probe/COMPLETE
