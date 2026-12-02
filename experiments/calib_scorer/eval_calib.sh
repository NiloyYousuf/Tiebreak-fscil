#!/usr/bin/env bash
# usage: eval_calib.sh W PY CODE_V6 BIMC_ROOT dataset
# Base-only selection of (K, eta) on the six pseudo-episodes (episode adapters), then the 20 released five-shot
# support draws, for the full Arbiter (repaired) and the names-only variant (class_name_only).
set -euo pipefail
W=$1; PY=$2; V6=$3; export BIMC_ROOT=$4; ds=$5
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CALIB_FEATS=$W/feats TMPDIR=$W/tmp PYTHONPYCACHEPREFIX=$W/tmp/pycache
mkdir -p $W/tmp $W/results $W/derived
[[ -d $W/code_v7 ]] || $PY $W/code/make_code_v7.py $V6 $W/code_v7 $W/code
C=$W/code_v7; MAPS=$BIMC_ROOT/experiments/ojcs_extensions_20260810/support_maps
for variant in repaired class_name_only; do
  op=$W/derived/$variant; mkdir -p $op
  art=$op/${ds}_calib_fecam.json
  [[ -f $art ]] || $PY -u $C/derive_multiscore_compact.py $ds calib_fecam --shots 5 --episodes 6 --variant $variant --out $art > $W/logs/derive_${ds}_$variant.log 2>&1
  out=$W/results/${ds}_$variant.json
  $PY -u $C/run_exact_multiscore.py $ds --anchors calib_fecam --shots 5 --variant $variant --operating-dir $op --seeds 1-20 \
      --support-map-dir $MAPS --out $out > $W/logs/eval_${ds}_$variant.log 2>&1
  echo "DONE $ds $variant $(date -Is)"
done
touch $W/results/EVAL_DONE_$ds
