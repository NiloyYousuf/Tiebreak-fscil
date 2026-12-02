#!/usr/bin/env bash
# One arm of the provider-transfer campaign on WORKERA: run_arm.sh <arm> [max_num_seqs]
#   arm = gemini-reencode | qwen3-8b | ministral-8b | qwen3-30b-a3b | mistral-small-24b
#   (the last two are generated on workerb, code/workerb/run_workerb_large.sh, and their banks copied here)
# Stages (each skips outputs that already exist):
#   1. generation (providers only; skipped when the bank exists, e.g. when it was generated on workerb and copied back);
#   2. encoding with the canonical CLIP ViT-B/16 recipe (gemini-reencode encodes the existing Gemini bank: no model calls);
#   3. per dataset and scorer, (K, eta) re-derived on base-only pseudo-sessions with this arm's cache, then the
#      20 released five-shot manifests evaluated with the frozen stable-ties-v2 code;
#   4. the arm's analysis. Markers: ARM_<arm>.STARTED / .COMPLETE / .FAILED.
set -Eeuo pipefail
ARM=$1; SEQS=${2:-256}
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
PYV=${R}/venv/bin/python
PY=${CONDA_ENV}/bin/python
CODE=${R}/code_v2
SUP=${BIMC_ROOT}/experiments/ojcs_extensions_20260810/support_maps
HUB=${HOME}/.cache/huggingface/hub
VARIANT=repaired
ANCHORS=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
DATASETS=(cifar100 miniimagenet cub200)
declare -A MODEL=(
  [qwen3-8b]=${HUB}/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
  [ministral-8b]=${HUB}/models--mistralai--Ministral-8B-Instruct-2410/snapshots/2f494a194c5b980dfb9772cb92d26cbb671fce5a
)
declare -A MODEL_ID=([qwen3-8b]=Qwen/Qwen3-8B [ministral-8b]=mistralai/Ministral-8B-Instruct-2410)

export BIMC_ROOT=${BIMC_ROOT}
export TMPDIR=${R}/tmp PYTHONPYCACHEPREFIX=${R}/tmp/pycache
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
test "$(hostname)" = cse-System-Product-Name
mkdir -p "${R}"/{banks,caches,derived,results,analysis,logs,tmp}
trap 'printf "exit=%d time=%s\n" "$?" "$(date --iso-8601=seconds)" > "${R}/ARM_${ARM}.FAILED"' ERR
rm -f "${R}/ARM_${ARM}.FAILED"
date --iso-8601=seconds > "${R}/ARM_${ARM}.STARTED"

# Frozen method snapshot (stable-ties-v2), copied once; hashes recorded.
if [[ ! -f ${CODE}/SNAPSHOT_SHA256SUMS ]]; then
  mkdir -p "${CODE}"
  cp ${WORK_ROOT}/tiebreak-final-proof-v2/code/*.py ${WORK_ROOT}/tiebreak-final-proof-v2/code/*.json "${CODE}/"
  (cd "${CODE}" && sha256sum *.py *.json > SNAPSHOT_SHA256SUMS)
fi

# run_exact_multiscore.py checkpoints after every seed under the final name, so a result counts as done only
# when all seeds are in it and the integrity gates were recorded; a derivation counts once it is valid JSON.
result_done() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if sorted(d["completed_seeds"])==sorted(d["seeds"]) and "all_pass" in d.get("integrity",{}) else 1)' "$1"; }
json_ok() { [[ -f $1 ]] && "${PY}" -c 'import json,sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null; }

bank_of() { if [[ $1 == gemini-reencode ]]; then echo "${R}/canonical_banks/$2_prompt_tensor_legacy.json"; else echo "${R}/banks/$1/$2.json"; fi; }

# 1. generation
if [[ ${ARM} != gemini-reencode ]]; then
  mkdir -p "${R}/banks/${ARM}"
  for ds in "${DATASETS[@]}"; do
    bank=$(bank_of "${ARM}" "${ds}")
    [[ -f ${bank} ]] && continue
    "${PYV}" "${R}/code/generate_bank.py" \
      --canonical-bank "${R}/canonical_banks/${ds}_prompt_tensor_legacy.json" \
      --model "${MODEL[$ARM]}" --model-id "${MODEL_ID[$ARM]}" --provider "${ARM}" \
      --out "${bank}" --checkpoint "${R}/banks/${ARM}/${ds}.checkpoint.jsonl" \
      --gpu-mem 0.80 --max-num-seqs "${SEQS}" >> "${R}/logs/generate_${ARM}_${ds}.log" 2>&1
  done
fi

# Encoding, derivation and evaluation need most of the 24 GB card, which other users' jobs may hold.
until [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge ${GPU_FREE_MB:-22000} ]]; do sleep 60; done

# 2. encoding
mkdir -p "${R}/caches/${ARM}"
for ds in "${DATASETS[@]}"; do
  cache=${R}/caches/${ARM}/${ds}_pair_proto_vitb16.pt
  [[ -f ${cache} ]] && continue
  "${PY}" "${R}/code/encode_bank.py" --bank "$(bank_of "${ARM}" "${ds}")" --out "${cache}" \
    --reference "${BIMC_ROOT}/external_prompts/${ds}_pair_proto_vitb16.pt" \
    > "${R}/logs/encode_${ARM}_${ds}.log" 2>&1
done

# 3. base-only derivation and target evaluation
joined=$(IFS=,; echo "${ANCHORS[*]}")
op=${R}/derived/${ARM}/k5
mkdir -p "${op}" "${R}/results/${ARM}/k5" "${R}/analysis/${ARM}"
for ds in "${DATASETS[@]}"; do
  cache=${R}/caches/${ARM}/${ds}_pair_proto_vitb16.pt
  for anchor in "${ANCHORS[@]}"; do
    artifact=${op}/${ds}_${anchor}.json
    json_ok "${artifact}" && continue
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
      "${PY}" "${CODE}/derive_multiscore_compact.py" "${ds}" "${anchor}" \
      --shots 5 --episodes 6 --variant "${VARIANT}" --pair-cache "${cache}" \
      --out "${artifact}" > "${R}/logs/derive_${ARM}_${ds}_${anchor}.log" 2>&1
  done
  result=${R}/results/${ARM}/k5/${ds}.json
  result_done "${result}" && continue
  rm -f "${result}" "${result}.tmp"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
    "${PY}" "${CODE}/run_exact_multiscore.py" "${ds}" \
    --anchors "${joined}" --seeds 1-20 --shots 5 --variant "${VARIANT}" \
    --operating-dir "${op}" --support-map-dir "${SUP}" --pair-cache "${cache}" \
    --out "${result}" > "${R}/logs/eval_${ARM}_${ds}.log" 2>&1
done

# 4. analysis
"${PY}" "${CODE}/analyze_exact_multiscore.py" --input-dir "${R}/results/${ARM}/k5" \
  --out "${R}/analysis/${ARM}/analysis.json" --markdown "${R}/analysis/${ARM}/RESULTS.md" \
  > "${R}/logs/analysis_${ARM}.log" 2>&1
trap - ERR
date --iso-8601=seconds > "${R}/ARM_${ARM}.COMPLETE"
