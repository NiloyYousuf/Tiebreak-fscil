#!/usr/bin/env bash
# usage: train_queue.sh W PY CODE_V6 BIMC_ROOT CIFAR_DIR CUB_DIR job...   (job = dataset:model)
set -u
W=$1; PY=$2; CODE=$3; export BIMC_ROOT=$4; CIFAR=$5; CUB=$6; shift 6
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
for job in "$@"; do
  ds=${job%%:*}; m=${job##*:}; out=$W/feats/$ds/feats_$m.pt
  [[ -f $out ]] && { echo "SKIP $job"; continue; }
  data=$CIFAR; [[ $ds == cub200 ]] && data=$CUB
  echo "START $job $(date -Is)"
  if $PY -u $W/code/calib_train.py --dataset $ds --model $m --repo $W/repo --code $CODE --data $data --out $out > $W/logs/train_${ds}_$m.log 2>&1; then
    echo "DONE $job $(date -Is)"; touch $W/feats/$ds/DONE_$m
  else
    echo "FAILED $job $(date -Is)"; touch $W/feats/$ds/FAILED_$m
  fi
done
echo "QUEUE_COMPLETE $(date -Is)"
