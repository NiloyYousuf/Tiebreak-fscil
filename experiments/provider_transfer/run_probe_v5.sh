#!/usr/bin/env bash
# Geometry probes for the eight-scorer manuscript (WORKERA): error locality and close-call pair evidence for the
# eight scorers, confused-pair geometry for SimpleShot, BiMC-Ens and FeCAM, and the two case pairs of Fig 3
# viewed with SimpleShot and BiMC-Ens. code_v5 (frozen rule + further scorers); five-shot (K, eta) of all eight.
set -Eeuo pipefail
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
export BIMC_ROOT=${BIMC_ROOT} TMPDIR=$R/tmp PYTHONPYCACHEPREFIX=$R/tmp/pycache
PY=${CONDA_ENV}/bin/python
V2=${WORK_ROOT}/tiebreak-final-proof-v2
OP=$R/v5/k5_all8; OUT=$R/v5/probe; SUP=$BIMC_ROOT/experiments/ojcs_extensions_20260810/support_maps
mkdir -p $OP $OUT
for a in clip_zeroshot teen bimc_sgl bimc_ens; do for ds in cifar100 cub200 miniimagenet; do cp -n $V2/derived/primary/k5/${ds}_${a}.json $OP/; done; done
cp -n $R/v5/k5_extras/*.json $OP/
exec 9>"$R/gpu.lock"; flock 9
until [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 15000 ]]; do sleep 60; done
for ds in cub200 cifar100 miniimagenet; do
  [[ -f $OUT/geometry_$ds.json ]] && continue
  $PY $R/code/probe_geometry.py $ds --code-dir $R/code_v5 --operating-dir $OP --support-map-dir $SUP \
    --anchors clip_zeroshot,simpleshot,teen,fecam,ranpac,tip_adapter,bimc_sgl,bimc_ens \
    --pair-scorers simpleshot,bimc_ens,fecam --seeds 1-20 --pair-seeds 5 --out $OUT/geometry_$ds.json > $OUT/probe_$ds.log 2>&1
done
$PY $R/code/probe_case.py cub200 --code-dir $R/code_v5 --operating-dir $OP --support-map-dir $SUP --seed 1 \
  --pairs 142:144,106:28 --scorers simpleshot,bimc_ens --out $OUT/case_cub200.json > $OUT/case_cub200.log 2>&1
date --iso-8601=seconds > $OUT/COMPLETE
