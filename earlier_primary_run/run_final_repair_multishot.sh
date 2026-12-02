#!/usr/bin/env bash
set -Eeuo pipefail

SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
MS_ROOT=${RUN_ROOT}/multishot
CODE_DIR=${RUN_ROOT}/code
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps
VARIANT=repaired
ANCHORS=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
DATASETS=(cifar100 cub200 miniimagenet)
SHOTS=(1 3 5 10 15 20)

export BIMC_ROOT=${SOURCE_ROOT}
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test -f "${RUN_ROOT}/PRIMARY_COMPLETE"
test -x "${PYTHON_BIN}"
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k*_seed*.json' | wc -l)" -eq 360
mkdir -p "${MS_ROOT}"/{derived,results/fixed5,results/rederived,analysis,logs}
date --iso-8601=seconds >"${MS_ROOT}/STARTED"
printf '%s\n' "${VARIANT}" >"${MS_ROOT}/FROZEN_VARIANT"

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("schema") == "tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset") == sys.argv[2]
    and d.get("anchor") == sys.argv[3]
    and d.get("variant") == "repaired"
    and d.get("method_revision") == "final-repaired-isotropic-prior-stable-ties-v2"
    and int(d.get("shots", -1)) == int(sys.argv[4])
    and int(d.get("episodes", -1)) == 6
    and d.get("best", {}).get("acc_selector", {}).get("algorithm")
        == "exact deployment-stable affine interval sweep"
    and d.get("trace")
    and all(
        row.get("acc_selector", {}).get("deployment_validation")
            == "exact per-row correctness vector"
        for row in d["trace"]
    )
    and all(
        row.get("acc_selector", {}).get("selection_domain")
            == "eta=0 plus deployment-representable open affine regions"
        for row in d["trace"]
    )
    and d.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
)
raise SystemExit(0 if ok else 1)
PY
}

for shots in "${SHOTS[@]}"; do
  mkdir -p "${MS_ROOT}/derived/k${shots}"
  for dataset in "${DATASETS[@]}"; do
    for anchor in "${ANCHORS[@]}"; do
      artifact="${MS_ROOT}/derived/k${shots}/${dataset}_${anchor}.json"
      if [[ "${shots}" -eq 5 ]]; then
        source="${RUN_ROOT}/derived/primary/k5/${dataset}_${anchor}.json"
        complete_derivation "${source}" "${dataset}" "${anchor}" 5
        cp -p "${source}" "${artifact}"
      elif ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
          "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
          "${dataset}" "${anchor}" --shots "${shots}" --episodes 6 \
          --variant "${VARIANT}" --out "${artifact}" \
          >"${MS_ROOT}/logs/derive_k${shots}_${dataset}_${anchor}.log" 2>&1
      fi
    done
  done
done

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text()); i = d.get("integrity", {})
ok = (
    d.get("dataset") == sys.argv[2]
    and int(d.get("shots", -1)) == int(sys.argv[3])
    and int(d.get("operating_shots", -1)) == int(sys.argv[4])
    and d.get("variant") == "repaired"
    and i.get("final_method_revision") == "final-repaired-isotropic-prior-stable-ties-v2"
    and d.get("completed_seeds") == list(range(1, 21))
    and i.get("all_pass") is True
    and i.get("correction_bounded") is True
    and i.get("correction_zero_sum") is True
    and i.get("base_pair_differences_preserved") is True
)
raise SystemExit(0 if ok else 1)
PY
}

joined_anchors=$(IFS=,; echo "${ANCHORS[*]}")
for shots in "${SHOTS[@]}"; do
  mkdir -p "${MS_ROOT}/results/rederived/k${shots}" "${MS_ROOT}/results/fixed5/k${shots}"
  for dataset in "${DATASETS[@]}"; do
    rederived="${MS_ROOT}/results/rederived/k${shots}/${dataset}.json"
    fixed="${MS_ROOT}/results/fixed5/k${shots}/${dataset}.json"
    if [[ "${shots}" -eq 5 ]]; then
      source="${RUN_ROOT}/results/primary/k5/${dataset}.json"
      complete_result "${source}" "${dataset}" 5 5
      cp -p "${source}" "${rederived}"
      cp -p "${source}" "${fixed}"
      continue
    fi
    if ! complete_result "${rederived}" "${dataset}" "${shots}" "${shots}"; then
      /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
        "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --anchors "${joined_anchors}" --seeds 1-20 --shots "${shots}" \
        --variant "${VARIANT}" --support-map-dir "${SUPPORT_DIR}" \
        --operating-dir "${MS_ROOT}/derived/k${shots}" --out "${rederived}" \
        >"${MS_ROOT}/logs/eval_rederived_k${shots}_${dataset}.log" 2>&1
    fi
    if ! complete_result "${fixed}" "${dataset}" "${shots}" 5; then
      /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
        "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --anchors "${joined_anchors}" --seeds 1-20 --shots "${shots}" \
        --variant "${VARIANT}" --support-map-dir "${SUPPORT_DIR}" \
        --operating-dir "${MS_ROOT}/derived/k5" --out "${fixed}" \
        >"${MS_ROOT}/logs/eval_fixed5_k${shots}_${dataset}.log" 2>&1
    fi
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_multishot_multiscore.py" \
  --run-dir "${MS_ROOT}" --out "${MS_ROOT}/analysis/analysis.json" \
  --markdown "${MS_ROOT}/analysis/RESULTS.md" >"${MS_ROOT}/logs/analysis.log" 2>&1
sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${MS_ROOT}/CODE_SHA256SUMS"
sha256sum "${MS_ROOT}"/derived/k*/*.json >"${MS_ROOT}/DERIVATION_SHA256SUMS"
sha256sum "${MS_ROOT}"/results/*/k*/*.json "${MS_ROOT}"/analysis/* \
  >"${MS_ROOT}/RESULT_SHA256SUMS"
date --iso-8601=seconds >"${MS_ROOT}/COMPLETE"
