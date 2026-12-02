#!/usr/bin/env bash
set -Eeuo pipefail

SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
AB_ROOT=${RUN_ROOT}/repair_ablation
CODE_DIR=${RUN_ROOT}/code
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps
ANCHORS=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
DATASETS=(cifar100 cub200 miniimagenet)
VARIANTS=(final_query_zscore final_no_variance_prior final_relative_fusion final_row_mean)

export BIMC_ROOT=${SOURCE_ROOT}
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test -f "${RUN_ROOT}/PRIMARY_COMPLETE"
test -x "${PYTHON_BIN}"
mkdir -p "${AB_ROOT}"/{derived,results,analysis,logs}
date --iso-8601=seconds >"${AB_ROOT}/STARTED"
printf '%s\n' "${VARIANTS[@]}" >"${AB_ROOT}/FROZEN_ABLATIONS"

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("schema") == "tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset") == sys.argv[2] and d.get("anchor") == sys.argv[3]
    and d.get("variant") == sys.argv[4] and int(d.get("shots", -1)) == 5
    and d.get("method_revision") == "final-repaired-isotropic-prior-stable-ties-v2"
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

for variant in "${VARIANTS[@]}"; do
  mkdir -p "${AB_ROOT}/derived/${variant}" "${AB_ROOT}/results/${variant}"
  for dataset in "${DATASETS[@]}"; do
    for anchor in "${ANCHORS[@]}"; do
      artifact="${AB_ROOT}/derived/${variant}/${dataset}_${anchor}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${variant}"; then
        /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
          "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
          "${dataset}" "${anchor}" --shots 5 --episodes 6 --variant "${variant}" \
          --out "${artifact}" \
          >"${AB_ROOT}/logs/derive_${variant}_${dataset}_${anchor}.log" 2>&1
      fi
    done
  done
done

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("dataset") == sys.argv[2] and d.get("variant") == sys.argv[3]
    and d.get("completed_seeds") == list(range(1, 21))
    and d.get("integrity", {}).get("all_pass") is True
    and d.get("integrity", {}).get("final_method_revision")
        == "final-repaired-isotropic-prior-stable-ties-v2"
)
raise SystemExit(0 if ok else 1)
PY
}

joined_anchors=$(IFS=,; echo "${ANCHORS[*]}")
for variant in "${VARIANTS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    result="${AB_ROOT}/results/${variant}/${dataset}.json"
    if ! complete_result "${result}" "${dataset}" "${variant}"; then
      /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
        "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --anchors "${joined_anchors}" --seeds 1-20 --shots 5 --variant "${variant}" \
        --operating-dir "${AB_ROOT}/derived/${variant}" \
        --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
        >"${AB_ROOT}/logs/eval_${variant}_${dataset}.log" 2>&1
    fi
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_final_repair_ablation.py" \
  --primary-dir "${RUN_ROOT}/results/primary/k5" \
  --ablation-dir "${AB_ROOT}/results" --out "${AB_ROOT}/analysis/analysis.json" \
  --markdown "${AB_ROOT}/analysis/RESULTS.md" >"${AB_ROOT}/logs/analysis.log" 2>&1
sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${AB_ROOT}/CODE_SHA256SUMS"
sha256sum "${AB_ROOT}"/derived/*/*.json >"${AB_ROOT}/DERIVATION_SHA256SUMS"
sha256sum "${AB_ROOT}"/results/*/*.json "${AB_ROOT}"/analysis/* \
  >"${AB_ROOT}/RESULT_SHA256SUMS"
date --iso-8601=seconds >"${AB_ROOT}/COMPLETE"
