#!/usr/bin/env bash
set -Eeuo pipefail

SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
RC_ROOT=${RUN_ROOT}/reconstructions
CODE_DIR=${RUN_ROOT}/code
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps
FDR_ASSET_ROOT=${SOURCE_ROOT}/experiments/tiebreak_fdr_20260812_final_guardfree_20260816/assets
VARIANT=repaired
DATASETS=(cifar100 cub200 miniimagenet)
ANCHORS=(hycal fdr)
SHOTS=(1 5 10 20)

export BIMC_ROOT=${SOURCE_ROOT}
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export TORCH_HOME=${RUN_ROOT}/cache/torch
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test -f "${RUN_ROOT}/PRIMARY_COMPLETE"
test -x "${PYTHON_BIN}"
for dataset in "${DATASETS[@]}"; do test -f "${FDR_ASSET_ROOT}/${dataset}.pt"; done
mkdir -p "${RC_ROOT}"/{derived,results,analysis,logs}
date --iso-8601=seconds >"${RC_ROOT}/STARTED"

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("dataset")==sys.argv[2] and d.get("anchor")==sys.argv[3]
    and int(d.get("shots",-1))==int(sys.argv[4])
    and d.get("variant")=="repaired"
    and d.get("method_revision")=="final-repaired-isotropic-prior-stable-ties-v2"
    and int(d.get("episodes",-1))==6
    and d.get("trace")
    and all(
        row.get("acc_selector", {}).get("algorithm")
            == "exact deployment-stable affine interval sweep"
        and row.get("acc_selector", {}).get("selection_domain")
            == "eta=0 plus deployment-representable open affine regions"
        and
        row.get("acc_selector", {}).get("deployment_validation")
            == "exact per-row correctness vector"
        for row in d["trace"]
    ))
raise SystemExit(0 if ok else 1)
PY
}

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text()); i=d.get("integrity",{})
ok=(d.get("dataset")==sys.argv[2] and int(d.get("shots",-1))==int(sys.argv[3])
    and d.get("variant")=="repaired"
    and d.get("completed_seeds")==list(range(1,21)) and i.get("all_pass") is True
    and i.get("final_method_revision")=="final-repaired-isotropic-prior-stable-ties-v2")
raise SystemExit(0 if ok else 1)
PY
}

for shots in "${SHOTS[@]}"; do
  mkdir -p "${RC_ROOT}/derived/k${shots}" "${RC_ROOT}/results/k${shots}" \
    "${RC_ROOT}/analysis/k${shots}"
  for dataset in "${DATASETS[@]}"; do
    for anchor in "${ANCHORS[@]}"; do
      artifact="${RC_ROOT}/derived/k${shots}/${dataset}_${anchor}.json"
      extra=()
      if [[ "${anchor}" == fdr ]]; then
        extra=(--fdr-asset "${FDR_ASSET_ROOT}/${dataset}.pt")
      fi
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
          "${dataset}" "${anchor}" --shots "${shots}" --episodes 6 \
          --variant "${VARIANT}" "${extra[@]}" --out "${artifact}" \
          >"${RC_ROOT}/logs/derive_k${shots}_${dataset}_${anchor}.log" 2>&1
      fi
    done
    result="${RC_ROOT}/results/k${shots}/${dataset}.json"
    if ! complete_result "${result}" "${dataset}" "${shots}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --anchors hycal,fdr --fdr-asset "${FDR_ASSET_ROOT}/${dataset}.pt" \
        --seeds 1-20 --shots "${shots}" --variant "${VARIANT}" \
        --operating-dir "${RC_ROOT}/derived/k${shots}" \
        --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
        >"${RC_ROOT}/logs/eval_k${shots}_${dataset}.log" 2>&1
    fi
  done
  "${PYTHON_BIN}" "${CODE_DIR}/analyze_exact_multiscore.py" \
    --input-dir "${RC_ROOT}/results/k${shots}" --anchors hycal,fdr \
    --out "${RC_ROOT}/analysis/k${shots}/analysis.json" \
    --markdown "${RC_ROOT}/analysis/k${shots}/RESULTS.md" \
    >"${RC_ROOT}/logs/analysis_k${shots}.log" 2>&1
done

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RC_ROOT}/CODE_SHA256SUMS"
sha256sum "${RC_ROOT}"/derived/k*/*.json >"${RC_ROOT}/DERIVATION_SHA256SUMS"
sha256sum "${RC_ROOT}"/results/k*/*.json "${RC_ROOT}"/analysis/k*/* \
  >"${RC_ROOT}/RESULT_SHA256SUMS"
date --iso-8601=seconds >"${RC_ROOT}/COMPLETE"
