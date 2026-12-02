#!/usr/bin/env bash
# usage: step.sh W PY BIMC_ROOT derive|eval dataset variant
set -euo pipefail
W=$1; PY=$2; export BIMC_ROOT=$3; what=$4; ds=$5; variant=$6
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CALIB_FEATS=$W/feats TMPDIR=$W/tmp PYTHONPYCACHEPREFIX=$W/tmp/pycache
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
C=$W/code_v7; op=$W/derived/$variant; mkdir -p $op $W/results $W/tmp
if [[ $what == derive ]]; then
  $PY -u $C/derive_multiscore_compact.py $ds calib_fecam --shots 5 --episodes 6 --variant $variant --out $op/${ds}_calib_fecam.json > $W/logs/derive_${ds}_$variant.log 2>&1
else
  out=$W/results/${ds}_$variant.json
  [[ -f $out ]] && mv $out $out.interrupted-$(date +%s)
  $PY -u $C/run_exact_multiscore.py $ds --anchors calib_fecam --shots 5 --variant $variant --operating-dir $op --seeds 1-20 \
      --support-map-dir $BIMC_ROOT/experiments/ojcs_extensions_20260810/support_maps --out $out > $W/logs/eval_${ds}_$variant.log 2>&1
fi
echo "STEP_DONE $what $ds $variant $(date -Is)"
