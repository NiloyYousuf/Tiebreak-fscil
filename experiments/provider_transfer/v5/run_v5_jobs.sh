#!/usr/bin/env bash
# Eight-scorer studies with code_v5: run_v5_jobs.sh <worker: workera|workerb> <job>...
# Jobs (each repeats a frozen study for the scorers it lacks, with the frozen study's own settings):
#   providers:<arm>   five-shot study with that provider's pair cache (SimpleShot, FeCAM, RanPAC, Tip-Adapter)
#   shots:<k>         support budget k in {1,3,10,15,20}: (K, eta) re-derived and evaluated with k supports
#   backbone:<tag>    miniImageNet with the rn101 / vitb16 / vitb32 / vitl14 feature bundle (WORKERA only)
#   orders            ten alternative class orders plus the canonical one, frozen five-shot (K, eta)
#   corruption        five support corruptions, frozen five-shot (K, eta)
#   sensitivity       one-variable K and eta grids around the selected (K, eta)
#   ablation:<variant> final_comparative_only | class_name_only | final_mismatched_comparative
#                     | final_no_support_check (the last also for CLIP zero-shot, TEEN, BiMC, BiMC-Ens)
#   bias              matched scalar new-class offset (WORKERA only; needs the five-shot reference results)
# Every job holds gpu.lock, waits for free GPU memory, and skips outputs that are already complete.
set -Eeuo pipefail
WORKER=$1; shift
case ${WORKER} in
  workera)  R=${WORK_ROOT}/tiebreak-provider-transfer-20261121; PY=${CONDA_ENV}/bin/python
        export BIMC_ROOT=${BIMC_ROOT} ;;
  workerb) R=${WORK_ROOT}/tiebreak-provider-transfer-20261121; PY=${R}/fscil-env/bin/python
        export BIMC_ROOT=${WORK_ROOT}/tiebreak-final-proof-worker/canonical_bimc_source ;;
  *) echo "unknown worker"; exit 2 ;;
esac
C=${R}/code_v5; V=${R}/v5
SUP=${BIMC_ROOT}/experiments/ojcs_extensions_20260810/support_maps
OPD=${V}/k5_extras                      # five-shot (K, eta) of the four further scorers (copied from scorers/derived)
ORD=${V}/orders_manifests                # frozen class-order manifests
BB=${BIMC_ROOT}/experiments/tiebreak_backbones_all_datasets_20260812_final_guardfree_20260816/bundles
EXTRA=(simpleshot fecam ranpac tip_adapter)
OLD4=(clip_zeroshot teen bimc_sgl bimc_ens)
DATASETS=(cifar100 cub200 miniimagenet)
export TMPDIR=${R}/tmp PYTHONPYCACHEPREFIX=${R}/tmp/pycache PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
mkdir -p "${V}/logs"
trap 'printf "exit=%d time=%s job=%s\n" "$?" "$(date --iso-8601=seconds)" "${JOB:-}" > "${V}/FAILED_${WORKER}"' ERR
rm -f "${V}/FAILED_${WORKER}"

result_done() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if sorted(d["completed_seeds"])==sorted(d["seeds"]) and "all_pass" in d.get("integrity",{}) else 1)' "$1"; }
json_ok() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null; }
gpu_wait() { until [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge ${GPU_FREE_MB:-15000} ]]; do sleep 60; done; }
derive() {  # derive <artifact> <log> <dataset> <anchor> [args...]
  local art=$1 log=$2; shift 2
  json_ok "${art}" && return 0
  "${PY}" "${C}/derive_multiscore_compact.py" "$@" --episodes 6 --out "${art}" > "${log}" 2>&1
}
evaluate() {  # evaluate <result> <log> <dataset> [args...]
  local res=$1 log=$2; shift 2
  result_done "${res}" && return 0
  rm -f "${res}" "${res}.tmp"
  "${PY}" "${C}/run_exact_multiscore.py" "$@" --seeds 1-20 --support-map-dir "${SUP}" --out "${res}" > "${log}" 2>&1
}
csv() { local IFS=,; echo "$*"; }

exec 9>"${R}/gpu.lock"
for JOB in "$@"; do
  flock 9; gpu_wait
  echo "$(date --iso-8601=seconds) start ${JOB}"
  case ${JOB} in
    providers:*)
      arm=${JOB#providers:}; O=${V}/providers/${arm}; mkdir -p "${O}/derived" "${O}/results" "${O}/logs"
      for ds in "${DATASETS[@]}"; do
        cache=${R}/caches/${arm}/${ds}_pair_proto_vitb16.pt; test -f "${cache}"
        for a in "${EXTRA[@]}"; do
          derive "${O}/derived/${ds}_${a}.json" "${O}/logs/derive_${ds}_${a}.log" "${ds}" "${a}" --shots 5 \
            --variant repaired --pair-cache "${cache}"
        done
        evaluate "${O}/results/${ds}.json" "${O}/logs/eval_${ds}.log" "${ds}" --anchors "$(csv "${EXTRA[@]}")" \
          --shots 5 --variant repaired --operating-dir "${O}/derived" --pair-cache "${cache}"
      done ;;
    shots:*)
      k=${JOB#shots:}; O=${V}/shots/k${k}; mkdir -p "${O}/derived" "${O}/results" "${O}/logs"
      anchors=("${EXTRA[@]}")
      # FeCAM's per-class covariance needs two images; it is undefined with one support and is left out there.
      [[ ${k} == 1 ]] && anchors=(simpleshot ranpac tip_adapter)
      for ds in "${DATASETS[@]}"; do
        ok=()
        for a in "${anchors[@]}"; do
          # The frozen selector refuses a selection it cannot reproduce exactly in the scorer's float32
          # lattice; such a cell is recorded (SELECTOR_REJECTED) and left out of this dataset's evaluation.
          if derive "${O}/derived/${ds}_${a}.json" "${O}/logs/derive_${ds}_${a}.log" "${ds}" "${a}" --shots "${k}" \
               --variant repaired; then ok+=("${a}")
          else echo "${ds} ${a} k${k}" >> "${O}/SELECTOR_REJECTED"; fi
        done
        evaluate "${O}/results/${ds}.json" "${O}/logs/eval_${ds}.log" "${ds}" --anchors "$(csv "${ok[@]}")" \
          --shots "${k}" --variant repaired --operating-dir "${O}/derived"
      done ;;
    backbone:*)
      tag=${JOB#backbone:}; O=${V}/backbones/${tag}; mkdir -p "${O}/derived" "${O}/results" "${O}/logs"
      for a in "${EXTRA[@]}"; do
        derive "${O}/derived/miniimagenet_${a}.json" "${O}/logs/derive_${a}.log" miniimagenet "${a}" --shots 5 \
          --variant repaired --backbone-bundle "${BB}/${tag}.pt"
      done
      evaluate "${O}/results/miniimagenet.json" "${O}/logs/eval.log" miniimagenet --anchors "$(csv "${EXTRA[@]}")" \
        --shots 5 --variant repaired --operating-dir "${O}/derived" --backbone-bundle "${BB}/${tag}.pt" ;;
    orders)
      O=${V}/orders; mkdir -p "${O}/results" "${O}/logs"
      for ds in "${DATASETS[@]}"; do
        for id in $(seq -w 0 10); do
          evaluate "${O}/results/${ds}_order${id}.json" "${O}/logs/eval_${ds}_${id}.log" "${ds}" \
            --anchors "$(csv "${EXTRA[@]}")" --shots 5 --variant repaired --operating-dir "${OPD}" \
            --novel-order "${ORD}/${ds}_order${id}.json"
        done
      done ;;
    corruption)
      O=${V}/corruption; mkdir -p "${O}/logs"
      for mode in drop_one duplicate_one cross_class_one base_mismatch_one antipodal_outlier_one; do
        mkdir -p "${O}/${mode}"
        for ds in "${DATASETS[@]}"; do
          evaluate "${O}/${mode}/${ds}.json" "${O}/logs/eval_${mode}_${ds}.log" "${ds}" \
            --anchors "$(csv "${EXTRA[@]}")" --shots 5 --variant repaired --operating-dir "${OPD}" \
            --support-corruption "${mode}"
        done
      done ;;
    sensitivity)
      O=${V}/sensitivity; mkdir -p "${O}/results" "${O}/logs"
      [[ -f ${O}/operating/manifest.json ]] || (cd "${C}" && TIEBREAK_ANCHORS="$(csv "${EXTRA[@]}")" "${PY}" \
        "${C}/build_operating_sensitivity.py" --source-dir "${OPD}" --out-dir "${O}/operating" > "${O}/logs/build.log" 2>&1)
      for setting in k002 k005 k010 k015 k020 k030 k040 kall e000 e025 e050 e075 e100 e125 e150 e200; do
        mkdir -p "${O}/results/${setting}"
        for ds in "${DATASETS[@]}"; do
          evaluate "${O}/results/${setting}/${ds}.json" "${O}/logs/eval_${setting}_${ds}.log" "${ds}" \
            --anchors "$(csv "${EXTRA[@]}")" --shots 5 --variant repaired \
            --operating-dir "${O}/operating/${setting}"
        done
      done ;;
    ablation:*)
      var=${JOB#ablation:}; O=${V}/ablations/${var}; mkdir -p "${O}/derived" "${O}/results" "${O}/logs"
      anchors=("${EXTRA[@]}"); [[ ${var} == final_no_support_check ]] && anchors=("${OLD4[@]}" "${EXTRA[@]}")
      for ds in "${DATASETS[@]}"; do
        for a in "${anchors[@]}"; do
          derive "${O}/derived/${ds}_${a}.json" "${O}/logs/derive_${ds}_${a}.log" "${ds}" "${a}" --shots 5 --variant "${var}"
        done
        evaluate "${O}/results/${ds}.json" "${O}/logs/eval_${ds}.log" "${ds}" --anchors "$(csv "${anchors[@]}")" \
          --shots 5 --variant "${var}" --operating-dir "${O}/derived"
      done ;;
    bias)
      O=${V}/bias; mkdir -p "${O}/derived" "${O}/results" "${O}/logs"
      for ds in "${DATASETS[@]}"; do
        for a in "${EXTRA[@]}"; do
          json_ok "${O}/derived/${ds}_${a}.json" || TIEBREAK_ANCHORS="$(csv "${EXTRA[@]}")" "${PY}" "${C}/derive_global_novel_bias.py" \
            "${ds}" "${a}" --episodes 6 --shots 5 --out "${O}/derived/${ds}_${a}.json" > "${O}/logs/derive_${ds}_${a}.log" 2>&1
        done
        json_ok "${O}/results/${ds}.json" || TIEBREAK_ANCHORS="$(csv "${EXTRA[@]}")" "${PY}" "${C}/run_global_novel_bias.py" "${ds}" \
          --bias-dir "${O}/derived" --support-map-dir "${SUP}" --reference-canonical "${R}/scorers/results/${ds}.json" \
          --seeds 1-20 --shots 5 --out "${O}/results/${ds}.json" > "${O}/logs/eval_${ds}.log" 2>&1
      done ;;
    *) echo "unknown job ${JOB}"; false ;;
  esac
  echo "$(date --iso-8601=seconds) done ${JOB}"
  touch "${V}/DONE_${JOB//:/_}"
  flock -u 9
done
trap - ERR
date --iso-8601=seconds > "${V}/COMPLETE_${WORKER}"
